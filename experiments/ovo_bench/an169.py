"""ovo-169 / T016 step 1 (2026-12-10, CPU, no GPU): does the memory at question time keep the questions' evidence seconds, compared with
seconds of the same age and frame change, with random keep, and with an even spread in time of the same size? Offline diagnostic (uses
LVBench evidence annotations). Reads the T009 log (results/r166, m166.py) and data/lvb_full_stream.jsonl (spans <= 120 s, as ovo-29).
Unit = (video, store layer, KV head). Questions are read at the end of the stream, so the memory is the one at the end of the video:
stored tokens + the recent window (always kept). Only image tokens are counted; seconds still in the recent window at the end are left out (kept by every rule). Rule code (first_close, replay, rule lengths) copied
unchanged from an166r.py. Rules (decisions): tasks/T016_evidence_screen.md section 3, written before the run.
Usage: python an169.py [results/r166] [--max_videos N]"""
import sys, os, json, glob, collections
import numpy as np
D = sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith('--') else 'results/r166'
MAXV = int(sys.argv[sys.argv.index('--max_videos') + 1]) if '--max_videos' in sys.argv else 0
EVMAX = 120; GRACE = 2; RNG = np.random.default_rng(16); NBOOT = 2000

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

Q = [json.loads(l) for l in open('data/lvb_full_stream.jsonl')]
QS = collections.defaultdict(list)
for q in Q:
    v = os.path.basename(q['video_rel']).split('.')[0]
    if q.get('ev_a') is None or q.get('ev_b') is None: continue
    a, b = sorted([float(q['ev_a']), float(q['ev_b'])])
    if b - a <= EVMAX: QS[v].append((q.get('id'), a, b))

RULES = ['current', 'random', 'spread_random', 'spread_score', 'rank_settles', 'halflife', 'per_head', 'w1', 'w2', 'w4']
per_video = {}; checks = []; corner = collections.defaultdict(list); nq_total = 0
files = sorted(f for f in glob.glob(f'{D}/*.npz') if 'smoke' not in f)
if MAXV: files = files[:MAXV]
for fz in files:
    v = os.path.basename(fz)[:-4]; Z = np.load(fz); M = json.load(open(f'{D}/{v}.json'))
    arr, ext, cell, CHG = Z['arr'], Z['ext'], Z['cell'].astype(int), Z['CHG']; nC = int(M['nC']); img = cell >= 0
    qs = QS.get(v, [])
    if not qs: print(f'{v}: no evidence span <= {EVMAX} s, skipped', flush=True); continue
    # evidence seconds per question, their union, and strata (age decile x frame-change tercile) for matching
    recent = (arr >= 0) & (ext < 0)   # still in the recent window at the end: always kept, so its seconds are left out of every measure
    inrec = np.zeros(nC, bool); inrec[arr[recent]] = True
    E = []
    for _, a, b in qs:
        s0, s1 = int(np.floor(a)), max(int(np.ceil(b)), int(np.floor(a)) + 1)
        e = np.arange(max(s0, 0), min(s1, nC)); E.append(e[~inrec[e]])
    E = [e for e in E if len(e)]; nq_total += len(E)
    if not E: continue
    evu = np.zeros(nC, bool)
    for e in E: evu[e] = True
    other = ~evu & ~inrec
    age = nC - 1 - np.arange(nC); abin = np.minimum((age * 10) // max(nC, 1), 9)
    c = CHG.astype(float).copy(); c[~np.isfinite(c)] = np.nanmedian(c)
    cbin = np.searchsorted(np.quantile(c, [1 / 3, 2 / 3]), c, side='right'); stratum = abin * 3 + cbin
    t = np.nonzero(ext >= 0)[0]; ex = ext[t].astype(np.int64); life = (ext[t] - arr[t]).astype(int); n = len(t); sec_t = arr[t].astype(np.int64)
    vals = {r: [] for r in RULES}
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
            for nm in RULES:
                k = t[mem[nm]]; txt_share = float((~img[k]).mean()); k = k[img[k]]
                cnt = np.bincount(arr[k], minlength=nC)[:nC]
                row = []
                for thr in (1, 4):
                    kept = (cnt >= thr).astype(float)
                    sm = np.full(30, np.nan)
                    for s_ in np.unique(stratum[other]): sm[s_] = kept[other & (stratum == s_)].mean()
                    cov = np.mean([kept[e].mean() for e in E]); mat = np.nanmean([np.nanmean(sm[stratum[e]]) if np.isfinite(sm[stratum[e]]).any() else np.nan for e in E])
                    row += [cov, mat]
                row.append(cnt[evu].mean() / max(cnt[other].mean(), 1e-9))   # tokens per evidence second / per other second
                row.append(txt_share)
                vals[nm].append(row)
                cc = np.bincount(cell[k], minlength=int(cell.max()) + 1); corner[nm].append(np.sort(cc)[-5:].sum() / max(cc.sum(), 1))
    per_video[v] = {nm: np.mean(vals[nm], axis=0) for nm in RULES}
    print(f'{v}: done, {len(E)} questions, nC {nC}, evidence seconds {int(evu.sum())}', flush=True)

V = sorted(per_video); X = {nm: np.array([per_video[v][nm] for v in V]) for nm in RULES}   # videos x [cov1, mat1, cov4, mat4, density, text share]
def boot(d):
    i = RNG.integers(0, len(d), (NBOOT, len(d))); m = d[i].mean(1); return float(d.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))
P = print
dm = [c_['drop_match'] for c_ in checks]; ok = min(dm) >= 0.999
P(f'\nvideos {len(V)}, questions with a span <= {EVMAX} s: {nq_total}, units {len(checks)}; mean over videos (each video = mean over its units and questions)')
P(f'CHECK replay of the current score vs logged drops: min {min(dm):.5f} -> {"pass" if ok else "FAIL: nothing below is decided"}; memory size per unit median {np.median([c_["N"] for c_ in checks]):.0f}')
P(f'  {"rule":14s} {"kept>=1":>8s} {"matched":>8s} {"gain [95% CI]":>24s} {"kept>=4":>8s} {"matched":>8s} {"gain":>7s} {"density ev/other":>16s} {"top-5 cells":>11s} {"text share":>10s}')
G = {}
for nm in RULES:
    x = X[nm]; g1 = boot(x[:, 0] - x[:, 1]); G[nm] = g1
    P(f'  {nm:14s} {x[:, 0].mean():8.3f} {x[:, 1].mean():8.3f} {g1[0]:+8.3f} [{g1[1]:+.3f}, {g1[2]:+.3f}] {x[:, 2].mean():8.3f} {x[:, 3].mean():8.3f} '
      f'{(x[:, 2] - x[:, 3]).mean():+7.3f} {x[:, 4].mean():16.3f} {np.mean(corner[nm]):11.3f} {x[:, 5].mean():10.3f}')
P('differences in evidence seconds kept (>= 1 token), video-level bootstrap:')
D_ = {}
for a_, b_ in [('current', 'spread_random'), ('current', 'random'), ('spread_score', 'spread_random'), ('spread_score', 'current')] + \
             [(r_, 'current') for r_ in ('rank_settles', 'halflife', 'per_head', 'w1', 'w2', 'w4')]:
    d = boot(X[a_][:, 0] - X[b_][:, 0]); D_[f'{a_}-{b_}'] = d
    P(f'  {a_:13s} - {b_:13s} {d[0]:+.3f} [{d[1]:+.3f}, {d[2]:+.3f}]')
d_cs = D_['current-spread_random']
dec = dict(score_finds_evidence_seconds=bool(ok and G['current'][0] >= 0.05),
           score_vs_spread=('score keeps more' if d_cs[1] > 0 else 'spread keeps more' if d_cs[2] < 0 else 'no clear difference'),
           to_qa_test=sorted([nm for nm in RULES if nm not in ('current', 'random', 'spread_random') and ok and G[nm][0] >= 0.05
                              and X[nm][:, 0].mean() >= X['spread_random'][:, 0].mean()], key=lambda nm: -G[nm][0])[:2])
P('RULES (T016 section 3, written 2026-12-10 before the run):')
P(f'  current score keeps evidence seconds above matched seconds (gain >= 0.05): {dec["score_finds_evidence_seconds"]}')
P(f'  current score vs even spread (CI of the difference): {dec["score_vs_spread"]}')
P(f'  to a question-answering test (gain >= 0.05 and kept >= even spread; at most 2): {dec["to_qa_test"] or "none"}')
out = 'smoke_evidence_screen.json' if MAXV else 'evidence_screen.json'
json.dump(dict(per_video={v: {nm: per_video[v][nm].tolist() for nm in RULES} for v in V}, checks=checks, diffs=D_, gains=G,
               corner={k: float(np.mean(x)) for k, x in corner.items()}, decisions=dec), open(f'{D}/{out}', 'w'), indent=1)
