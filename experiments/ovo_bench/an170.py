"""ovo-170 / T016 step 2 analysis (CPU, offline diagnostic): does each memory keep what the question reads on the full cache?
Reads results/r170/<video>.qatt.npz + .jsonl (m170.py: question attention per token at layers 3/7/11 per KV head, full KV, original
order) and the T009 log results/r166 (memories replayed exactly as an169.py: functions and the per-unit block copied unchanged).
Per question and unit (video, layer, KV head), over image tokens that left the recent window (recent-window tokens are kept by every
memory and are left out, as an169.py):
  attention kept  = share of the question's attention on these tokens that falls on tokens the memory keeps
  read kept       = share of the top 1% of these tokens by the question's attention that the memory keeps
  evidence enrichment (questions with a span <= 120 s) = attention share on evidence seconds / token share of evidence seconds
Per video = mean over units and questions; mean over videos; video-level bootstrap. Rules: tasks/T016_evidence_screen.md section 4b.
Usage: python an170.py [results/r170] [results/r166] [--max_videos N]"""
import sys, os, json, glob, collections
import numpy as np
pos = [a for a in sys.argv[1:] if not a.startswith('--') and not a.isdigit()]
DQ = pos[0] if len(pos) > 0 else 'results/r170'; D = pos[1] if len(pos) > 1 else 'results/r166'
MAXV = int(sys.argv[sys.argv.index('--max_videos') + 1]) if '--max_videos' in sys.argv else 0
EVMAX = 120; GRACE = 2; RNG = np.random.default_rng(16); NBOOT = 2000; TOP = 0.01

def first_close(below, life, k):   # copied unchanged from an166.py / an166r.py
    T, A = below.shape; b = below.copy(); b[np.arange(A)[None] >= life[:, None]] = True
    ok = np.ones((T, A), bool)
    for s in range(k): ok[:, :A - s] &= b[:, s:]; ok[:, A - s:] &= True
    ok[:, :GRACE] = False; ok &= np.arange(A)[None] < life[:, None]
    has = ok.any(1); first = np.where(has, ok.argmax(1), life)
    return first

def replay_end(score, ex, cap, nC):   # an166r.replay, end state only
    order = np.argsort(ex, kind='stable'); bnd = np.searchsorted(ex[order], np.arange(nC + 1))
    drop = np.full(len(ex), -1, np.int64); st = np.zeros(0, np.int64)
    for k in range(nC):
        new = order[bnd[k]:bnd[k + 1]]; ids = np.concatenate([st, new]) if len(new) else st; c = int(cap[k])
        if len(ids) > c:
            keep = np.argpartition(-score[ids], c - 1)[:c] if c > 0 else np.zeros(0, np.int64)
            m = np.ones(len(ids), bool); m[keep] = False; drop[ids[m]] = k; st = ids[keep]
        else:
            st = ids
    return drop, np.sort(st)

def spread(sec, N, nC, within):
    """even spread in time: each second gets the same quota (water-filling over the tokens it has); inside a second the tokens with the
    highest `within` are kept. Online-feasible (only drops: quotas shrink as seconds accumulate)."""
    avail = np.bincount(sec, minlength=nC)
    lo, hi = 0, int(avail.max())
    while lo < hi:
        q = (lo + hi + 1) // 2
        if np.minimum(avail, q).sum() <= N: lo = q
        else: hi = q - 1
    quota = np.minimum(avail, lo); rest = N - quota.sum()
    extra = np.nonzero(avail > quota)[0]
    if rest > 0 and len(extra): quota[RNG.choice(extra, min(rest, len(extra)), replace=False)] += 1
    od = np.lexsort((-within, sec)); start = np.concatenate([[0], np.cumsum(avail)[:-1]])
    rank = np.empty(len(sec), np.int64); rank[od] = np.arange(len(sec)) - start[sec[od]]
    return np.nonzero(rank < quota[sec])[0]

Q = {}
for l in open('data/lvb_full_stream.jsonl'):
    q = json.loads(l); Q[q['id']] = q
RULES = ['current', 'random', 'spread_random', 'spread_score', 'rank_settles', 'halflife', 'per_head', 'w1', 'w2', 'w4']
per_video = {}; checks = []; enr = []; byok = collections.defaultdict(list); nq_total = 0
files = sorted(f for f in glob.glob(f'{DQ}/*.qatt.npz') if 'smoke' not in os.path.basename(f))
if MAXV: files = files[:MAXV]
for fq in files:
    v = os.path.basename(fq)[:-len('.qatt.npz')]
    if not os.path.exists(f'{D}/{v}.npz'): print(f'{v}: no T009 log, skipped', flush=True); continue
    QA = np.load(fq); rows = [json.loads(l) for l in open(f'{DQ}/{v}.jsonl')]; qrows = [r for r in rows if r['kind'] == 'q']
    Z = np.load(f'{D}/{v}.npz'); M = json.load(open(f'{D}/{v}.json'))
    arr, ext, cell, CHG = Z['arr'], Z['ext'], Z['cell'].astype(int), Z['CHG']; nC = int(M['nC']); img = cell >= 0
    vrow = [r for r in rows if r['kind'] == 'video'][0]; assert vrow['T'] == len(cell), (v, vrow['T'], len(cell))
    t = np.nonzero(ext >= 0)[0]; ex = ext[t].astype(np.int64); life = (ext[t] - arr[t]).astype(int); n = len(t); sec_t = arr[t].astype(np.int64)
    cand = t[img[t]]                    # image tokens that left the recent window: the set every measure is over
    ok_q = {r['id']: int(np.argmax(r['lg']['full@o0']) == r['gt']) for r in qrows}
    evsec = {}
    for r in qrows:
        q = Q.get(r['id'], {})
        if q.get('ev_a') is None or q.get('ev_b') is None: continue
        a, b = sorted([float(q['ev_a']), float(q['ev_b'])])
        if b - a <= EVMAX: evsec[r['id']] = (int(np.floor(a)), max(int(np.ceil(b)), int(np.floor(a)) + 1))
    nq_total += len(qrows)
    vals = {r: [] for r in RULES}; vals_ok = {r: {0: [], 1: []} for r in RULES}
    for li in M['store_layers']:
        A_all = Z[f'L{li}_A'].astype(np.float32); EVs = Z[f'L{li}_EV']
        for h in range(A_all.shape[0]):
            dr = Z[f'L{li}_DROP'][h, t].astype(np.int64)
            cap = np.cumsum(np.bincount(ex, minlength=nC)[:nC]) - np.cumsum(np.bincount(dr[dr >= 0], minlength=nC)[:nC])
            U = Z[f'L{li}_U'][h, t].astype(np.float64); N = int(cap[-1])
            A = np.nan_to_num(A_all[h, t]); Amax = A.shape[1]
            ages = np.arange(1, Amax + 1)[None]; ch = np.minimum(arr[t][:, None] + ages, nC - 1)
            Af = A * (np.arange(Amax)[None] < life[:, None]); cum = np.cumsum(Af, 1); grp = arr[t]
            def score_to(ln_): return cum[np.arange(len(ln_)), np.clip(ln_ - 1, 0, Amax - 1)] * (ln_ > 0)
            ratio = np.where(ages <= life[:, None], A / EVs[ch], np.nan); below = np.nan_to_num(ratio, nan=0.0) < 1
            peak = np.maximum.accumulate(Af, 1)
            pct = np.zeros_like(cum); gs = np.bincount(grp, minlength=nC); st0 = np.concatenate([[0], np.cumsum(gs)[:-1]])
            for a_ in range(Amax):
                od = np.lexsort((cum[:, a_], grp)); rk = np.empty(len(od)); rk[od] = np.arange(len(od)) - st0[grp[od]]
                pct[:, a_] = rk / np.maximum(gs[grp] - 1, 1)
            settle = np.zeros_like(below); settle[:, 1:] = np.abs(np.diff(pct, axis=1)) < 0.05
            fade = first_close(below, life, 2); early = arr[t] < 0.2 * nC
            Xh = int(np.median(fade[early])) if early.any() else int(np.median(fade))
            scores = dict(random=RNG.random(n), rank_settles=score_to(first_close(settle, life, 2)),
                          halflife=score_to(first_close(Af < 0.5 * peak, life, 2)),
                          per_head=score_to(np.minimum(np.full(n, max(Xh, GRACE + 1)), life)),
                          **{f'w{k}': score_to(np.minimum(np.full(n, k), life)) for k in (1, 2, 4)})
            d0, st_cur = replay_end(U, ex, cap, nC)
            checks.append(dict(video=v, layer=li, head=h, drop_match=float(np.mean(d0 == dr)), N=N,
                               logged_N=int(((dr < 0)).sum())))
            mem = dict(current=np.nonzero(dr < 0)[0])   # logged memory at the end
            for nm, s_ in scores.items(): mem[nm] = replay_end(s_, ex, cap, nC)[1]
            mem['spread_random'] = spread(sec_t, N, nC, RNG.random(n)); mem['spread_score'] = spread(sec_t, N, nC, U)
            keep = {nm: np.zeros(len(cell), bool) for nm in RULES}
            for nm in RULES: keep[nm][t[mem[nm]]] = True
            for r in qrows:
                att = QA[f"q{r['id']}_L{li}"][h].astype(np.float64)[cand]; tot = att.sum()
                if tot <= 0: continue
                kth = max(1, int(round(TOP * len(cand)))); top = np.argpartition(-att, kth - 1)[:kth]
                if li == M['store_layers'][0] and h == 0 and r['id'] in evsec:
                    s0, s1 = evsec[r['id']]; e = (arr[cand] >= s0) & (arr[cand] < s1)
                    if e.any() and (~e).any(): enr.append((v, (att[e].sum() / tot) / e.mean()))
                for nm in RULES:
                    kp = keep[nm][cand]; x = (att[kp].sum() / tot, kp[top].mean())
                    vals[nm].append(x); vals_ok[nm][ok_q[r['id']]].append(x[0])
    per_video[v] = {nm: np.mean(vals[nm], axis=0) for nm in RULES}
    for nm in RULES:
        for o in (0, 1):
            if vals_ok[nm][o]: byok[(nm, o)].append(np.mean(vals_ok[nm][o]))
    print(f'{v}: done, {len(qrows)} questions, right {sum(ok_q.values())}', flush=True)

V = sorted(per_video); X = {nm: np.array([per_video[v][nm] for v in V]) for nm in RULES}
def boot(d):
    i = RNG.integers(0, len(d), (NBOOT, len(d))); m = d[i].mean(1); return float(d.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))
P = print
dm = [c_['drop_match'] for c_ in checks]; okr = min(dm) >= 0.999
P(f'\nvideos {len(V)}, questions {nq_total}, units {len(checks)}; mean over videos (each video = mean over its units and questions)')
P(f'CHECK replay of the current score vs logged drops: min {min(dm):.5f} -> {"pass" if okr else "FAIL: nothing below is decided"}')
ev_ = np.array([e for _, e in enr]); evm = float(np.median(ev_)) if len(ev_) else float('nan')
P(f'target check: evidence enrichment of the question attention (layer 3, head 0; {len(ev_)} questions with a span <= {EVMAX} s): median {evm:.2f}, '
  f'share > 1 {np.mean(ev_ > 1) if len(ev_) else float("nan"):.3f}')
P(f'  {"memory":14s} {"attention kept":>15s} {"read tokens kept":>17s} {"att kept: right / wrong (videos)":>34s}')
for nm in RULES:
    x = X[nm]; r1 = np.mean(byok[(nm, 1)]) if byok[(nm, 1)] else np.nan; r0 = np.mean(byok[(nm, 0)]) if byok[(nm, 0)] else np.nan
    P(f'  {nm:14s} {x[:, 0].mean():15.3f} {x[:, 1].mean():17.3f} {r1:16.3f} / {r0:.3f}')
P('differences in attention kept, video-level bootstrap:')
D_ = {}
for a_, b_ in [('current', 'spread_random'), ('current', 'random'), ('spread_score', 'spread_random'), ('spread_score', 'current')] + \
             [(r_, 'current') for r_ in ('rank_settles', 'halflife', 'per_head', 'w1', 'w2', 'w4')]:
    d = boot(X[a_][:, 0] - X[b_][:, 0]); D_[f'{a_}-{b_}'] = d
    P(f'  {a_:13s} - {b_:13s} {d[0]:+.3f} [{d[1]:+.3f}, {d[2]:+.3f}]')
d_cs = D_['current-spread_random']
dec = dict(target_meaningful=bool(evm >= 2), score_vs_spread=('score keeps more' if d_cs[1] > 0 else 'spread keeps more' if d_cs[2] < 0 else 'no clear difference'))
P('RULES (T016 section 4b, written 2026-12-10 before the run):')
P(f'  per-token target meaningful (median evidence enrichment >= 2): {dec["target_meaningful"]}{"" if dec["target_meaningful"] else " -> numbers below are descriptive only"}')
P(f'  current score vs even spread on attention kept: {dec["score_vs_spread"]}')
cur_k = float(X['current'][:, 0].mean()); dec['room_for_better_score'] = bool(cur_k <= 0.50)
P(f'  room for a better score (current attention kept {cur_k:.3f} <= 0.50, added 2026-12-10 before the full run): {dec["room_for_better_score"]}'
  f'{" -> CPU-only scoring ticket (T017)" if dec["room_for_better_score"] else " -> no new scoring ticket"}')
out = 'smoke_question_reads.json' if MAXV else 'question_reads.json'
json.dump(dict(per_video={v: {nm: per_video[v][nm].tolist() for nm in RULES} for v in V}, checks=checks, diffs=D_, enrichment=[(a, float(b)) for a, b in enr],
               decisions=dec), open(f'{DQ}/{out}', 'w'), indent=1)
