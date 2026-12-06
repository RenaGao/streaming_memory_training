"""ovo-166 / T009 analysis (CPU). Reads results/r166/<video>.npz + .json from m166.py and prints one table per question plus the decision
of each rule fixed in tasks/T009_attention_course_check.md before the run. Units: attention a token gets in one chunk divided by the
even share of that chunk (1.0 = what it would get if attention were uniform over the cache). Tokens: visual tokens that left the recent
window. Grace = ages 1-2 are never a closing point.
Usage: python an166.py [results/r166]   (writes summary.json and, if matplotlib is present, four PNGs into the same folder)"""
import sys, os, json, glob
import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
D = sys.argv[1] if len(sys.argv) > 1 else 'results/r166'
GRACE = 2; RNG = np.random.default_rng(0)

def first_close(below, life, k):
    """last counted age per token: the window closes before the first age >= GRACE+1 that starts a run of k ages below the even share
    (ages past the token's life count as below); no such run -> the whole life is counted."""
    T, A = below.shape; b = below.copy(); b[np.arange(A)[None] >= life[:, None]] = True
    ok = np.ones((T, A), bool)
    for s in range(k): ok[:, :A - s] &= b[:, s:]; ok[:, A - s:] &= True
    ok[:, :GRACE] = False; ok &= np.arange(A)[None] < life[:, None]
    has = ok.any(1); first = np.where(has, ok.argmax(1), life)
    return first   # = number of counted ages (index of first closing age)

def recovery(ratio, life, k):
    """share of runs of k ages below the even share (starting at age >= GRACE+1, ending before the last age) followed by an age at or
    above it within the next 3 ages of the token's life."""
    T, A = ratio.shape; below = ratio < 1; above = ratio >= 1; n_run = n_rec = 0
    for a in range(GRACE, A - k):
        run = np.ones(T, bool)
        for s in range(k): run &= below[:, a + s]
        start = run & ((a == GRACE) | ~below[:, a - 1]) & (a + k < life)
        if not start.any(): continue
        nxt = np.zeros(T, bool)
        for s in range(3):
            c = a + k + s
            if c < A: nxt |= above[:, c] & (c < life)
        n_run += int(start.sum()); n_rec += int((start & nxt).sum())
    return n_rec / max(n_run, 1), n_run

def spearman(x, y):
    rx = np.argsort(np.argsort(x)); ry = np.argsort(np.argsort(y)); return float(np.corrcoef(rx, ry)[0, 1])
def top_overlap(x, y, frac=0.5):
    n = max(1, int(len(x) * frac)); a = set(np.argsort(-x)[:n]); b = set(np.argsort(-y)[:n]); return len(a & b) / n

rows = []; curves = []; peaks_rows = []
files = sorted(glob.glob(f'{D}/*.npz'))
assert files, f'no npz in {D}'
for fz in files:
    v = os.path.basename(fz)[:-4]; Z = np.load(fz); M = json.load(open(f'{D}/{v}.json'))
    arr, ext, cell, CHG = Z['arr'], Z['ext'], Z['cell'], Z['CHG']; nC = M['nC']
    for li in M['store_layers']:
        A_all = Z[f'L{li}_A'].astype(np.float32); EV = Z[f'L{li}_EV']; NKV = A_all.shape[0]
        for h in range(NKV):
            t = np.nonzero((ext >= 0) & (cell >= 0))[0]; life = (ext[t] - arr[t]).astype(int)
            A = np.nan_to_num(A_all[h, t]); Amax = A.shape[1]
            ages = np.arange(1, Amax + 1)[None]; ch = np.minimum(arr[t][:, None] + ages, nC - 1)
            ratio = np.where(ages <= life[:, None], A / EV[ch], np.nan)
            U = Z[f'L{li}_U'][h, t].astype(np.float64); RF = Z[f'L{li}_RF'][h, t].astype(np.float64); SC = Z[f'L{li}_SC'][h, t].astype(np.float64)
            r = dict(video=v, layer=li, head=h, n_tok=len(t), median_life=float(np.median(life)))
            # 1. fluctuation
            for k in (1, 2, 3):
                r[f'recover_after_{k}'], r[f'runs_{k}'] = recovery(np.nan_to_num(ratio, nan=0.0), life, k); r[f'recovered_{k}'] = r[f'recover_after_{k}'] * r[f'runs_{k}']
            # 2. fade lengths for k = 1, 2, 3; spread and within-chunk share; ranking change vs the current score
            below = np.nan_to_num(ratio, nan=0.0) < 1
            for k in (1, 2, 3):
                ln = first_close(below, life, k); r[f'len_med_{k}'] = float(np.median(ln)); q1, q3 = np.percentile(ln, [25, 75]); r[f'len_iqr_{k}'] = float(q3 - q1)
                r[f'len_full_{k}'] = float(np.mean(ln >= life)); r[f'len_le3_{k}'] = float(np.mean(ln <= 3))
                tot = np.var(ln); grp = arr[t]; mu = np.bincount(grp, ln, minlength=nC) / np.maximum(np.bincount(grp, minlength=nC), 1)
                r[f'within_chunk_share_{k}'] = float(np.var(ln - mu[grp]) / tot) if tot > 0 else 0.0
                fs = (A * (np.arange(Amax)[None] < ln[:, None])).sum(1)
                r[f'rho_fade_vs_U_{k}'] = spearman(fs, U); r[f'top50_fade_vs_U_{k}'] = top_overlap(fs, U)
                if h == 0 and k == 2: curves.append((v, li, ratio[:200], ln[:200]))
            # 3. copies: same-cell share and splitting among near-identical keys
            r['same_cell_share_med'] = float(np.median(SC / np.maximum(U, 1e-9)))
            MC = Z[f'L{li}_MC'][h].astype(np.float32); BM = Z[f'L{li}_BM'][h]; N9 = Z[f'L{li}_N9'][h].astype(int)
            # review F1 (2026-12-07): a group = connected component of best-match links with cosine > 0.9 (symmetric: earlier and later
            # copies alike). Approximation: only each token's best earlier match is logged, so chains are followed but not every pair.
            m9 = (MC > 0.9) & (BM >= 0); tl = np.nonzero(m9)[0]; NA = len(arr)
            g = sp.coo_matrix((np.ones(len(tl)), (tl, BM[tl])), shape=(NA, NA)); _, comp = connected_components(g, directed=False)
            csize = np.bincount(comp, minlength=comp.max() + 1); dup = csize[comp[t]] - 1
            Ufull = np.zeros(NA); Ufull[t] = U; G_ = np.bincount(comp, Ufull, minlength=comp.max() + 1)[comp[t]]
            med = np.median(U) or 1e-9; gmed = np.median(G_) or 1e-9
            for name, lo, hi in (('d0', 0, 0), ('d1_2', 1, 2), ('d3_5', 3, 5), ('d6p', 6, 10 ** 9), ('d3p', 3, 10 ** 9)):   # d3p: rule 3 (review F2)
                sel = (dup >= lo) & (dup <= hi); r[f'n_{name}'] = int(sel.sum())
                r[f'U_rel_{name}'] = float(np.median(U[sel]) / med) if sel.any() else np.nan; r[f'G_rel_{name}'] = float(np.median(G_[sel]) / gmed) if sel.any() else np.nan
            # 5. REFOCUS-style score and early-stream inflation
            r['rho_RF_vs_U'] = spearman(RF, U); r['top50_RF_vs_U'] = top_overlap(RF, U)
            Ue = np.nansum(ratio, 1)   # score in even-share units
            dec = np.minimum((arr[t] * 10) // max(nC, 1), 9)
            for nm, x in (('U', U), ('RF', RF), ('Ueven', Ue)):
                m = [np.median(x[dec == d]) if (dec == d).any() else np.nan for d in range(10)]
                r[f'early_infl_{nm}'] = float(m[0] / np.nanmedian(m[2:])) if np.nanmedian(m[2:]) > 0 else np.nan
            # 6. T012 screening: X candidates simulated on the log (k = 2 runs below threshold where a rule needs one)
            Af = A * (np.arange(Amax)[None] < life[:, None]); cum = np.cumsum(Af, 1); grp = arr[t]
            def score_to(ln_): return cum[np.arange(len(ln_)), np.clip(ln_ - 1, 0, Amax - 1)] * (ln_ > 0)
            def rand_len(ln_):   # random-length control: same length distribution, shuffled across tokens, capped at life
                return np.minimum(RNG.permutation(ln_), life)
            cand = {}
            cand['fade'] = first_close(below, life, 2)
            peak = np.maximum.accumulate(Af, 1); cand['halflife'] = first_close(Af < 0.5 * peak, life, 2)
            pct = np.zeros_like(cum); od0 = np.argsort(grp, kind='stable'); gs = np.bincount(grp, minlength=nC); st0 = np.concatenate([[0], np.cumsum(gs)[:-1]])
            for a in range(Amax):
                od = np.lexsort((cum[:, a], grp)); rk = np.empty(len(od)); rk[od] = np.arange(len(od)) - st0[grp[od]]
                pct[:, a] = rk / np.maximum(gs[grp] - 1, 1)
            settle = np.zeros_like(below); settle[:, 1:] = np.abs(np.diff(pct, axis=1)) < 0.05
            cand['rank_settles'] = first_close(settle, life, 2)
            early = arr[t] < 0.2 * nC; Xh = int(np.median(cand['fade'][early])) if early.any() else int(np.median(cand['fade']))
            cand['per_head'] = np.minimum(np.full(len(t), max(Xh, GRACE + 1)), life); r['per_head_X'] = Xh
            for nm, ln_ in cand.items():
                fs_ = score_to(ln_); fr_ = score_to(rand_len(ln_))
                r[f'X_{nm}_len'] = float(np.mean(ln_)); r[f'X_{nm}_top50'] = top_overlap(fs_, U); r[f'X_{nm}_rand_top50'] = top_overlap(fr_, U); r[f'X_{nm}_vs_rand'] = top_overlap(fs_, fr_)
            for N in (1, 2, 4, 8):   # T004 doubling grid: fixed windows, overlap with the current score (16 s lies past the recent window: not logged)
                r[f'G_w{N}_top50'] = top_overlap(score_to(np.minimum(np.full(len(t), N), life)), U)
            oc = np.maximum(U - SC, 0); r['X_other_content_len'] = float(np.mean(life)); r['X_other_content_top50'] = top_overlap(oc, U)
            oc_r = np.maximum(U - RNG.permutation(SC), 0); r['X_other_content_rand_top50'] = top_overlap(oc_r, U); r['X_other_content_vs_rand'] = top_overlap(oc, oc_r)
            rows.append(r)
            # 4. surprise peaks vs window closings (k = 2), every KV head: a unit = (video, layer, KV head) as in the ticket (review F4)
            if True:
                ln = first_close(below, life, 2); closed = ln < life; cchunk = arr[t][closed] + ln[closed] + 1
                alive = np.zeros(nC); np.add.at(alive, np.minimum(arr[t] + 1, nC - 1), 1); np.add.at(alive, np.minimum(ext[t] + 1, nC - 1), -1); alive = np.maximum(np.cumsum(alive), 1)
                rate = np.bincount(np.minimum(cchunk, nC - 1), minlength=nC) / alive
                c = np.nan_to_num(CHG, nan=-1); thr = np.quantile(c[c >= 0], 0.9) if (c >= 0).any() else np.inf; pk = np.nonzero(c >= thr)[0]
                def ratio_at(p):
                    near = np.zeros(nC, bool); near[np.clip(p, 0, nC - 1)] = True; near[np.clip(p + 1, 0, nC - 1)] = True
                    return rate[near].mean() / max(rate[~near].mean(), 1e-12)
                obs = ratio_at(pk); null = [ratio_at((pk + RNG.integers(30, max(31, nC - 30))) % nC) for _ in range(200)]
                peaks_rows.append(dict(video=v, layer=li, head=h, n_peaks=len(pk), close_ratio=float(obs), null_p95=float(np.percentile(null, 95)), null_med=float(np.median(null))))

def agg(key): return float(np.nanmedian([r[key] for r in rows]))
P = print
for fz in files:   # review F10: the smoke check repeats on the first video of part 0; report it
    sm = json.load(open(fz[:-4] + '.json')).get('smoke')
    if sm: P(f'run CHECK on {os.path.basename(fz)[:-4]}: {sm}')
P(f'videos {len(files)}, (video, layer, KV head) units {len(rows)}, tokens {sum(r["n_tok"] for r in rows)}')
P('\n1. Fluctuation: share of below-even-share runs followed by a recovery within 3 s (pooled over all runs = the rule; median over units shown too)')
rec = {k: sum(r[f'recovered_{k}'] for r in rows) / max(sum(r[f'runs_{k}'] for r in rows), 1) for k in (1, 2, 3)}
for k in (1, 2, 3): P(f'  run of {k}: pooled {rec[k]:.3f}  (median over units {agg(f"recover_after_{k}"):.3f}; runs {sum(r[f"runs_{k}"] for r in rows)})')
K = next((k for k in (1, 2, 3) if rec[k] <= 0.30), None)
P(f'  RULE (recovery <= 0.30): close after {K} age(s) in a row below the even share' if K else '  RULE: no k <= 3 has recovery <= 0.30 -> attention is too noisy for a fade rule; report and stop T009b')
Kp = K or 3
P(f'\n2. Window lengths with k = {Kp} (seconds counted; median over units)')
for nm in ('len_med', 'len_iqr', 'len_full', 'len_le3', 'within_chunk_share', 'rho_fade_vs_U', 'top50_fade_vs_U'): P(f'  {nm}: {agg(f"{nm}_{Kp}"):.3f}')
spread_ok = agg(f'len_iqr_{Kp}') >= 2 and agg(f'within_chunk_share_{Kp}') >= 0.2; diff_ok = agg(f'top50_fade_vs_U_{Kp}') < 0.9
P(f'  RULE (IQR >= 2 s and within-chunk share >= 0.2): per-token windows {"worth it" if spread_ok else "NOT worth it (lengths too uniform)"}')
P(f'  RULE (top-half overlap with the current score < 0.9): fade ranking {"differs enough to test" if diff_ok else "is almost the current ranking -> T009b unlikely to change answers"}')
P('\n3. Copies (copies = other members of the token\'s group: chains of best matches with cosine > 0.9; same-chunk copies not searched)')
P(f'  share of a token\'s attention from the same frame cell in later chunks: {agg("same_cell_share_med"):.3f}')
for nm in ('d0', 'd1_2', 'd3_5', 'd6p', 'd3p'): P(f'  near copies {nm:5s}: n {int(np.nansum([r[f"n_{nm}"] for r in rows])):9d}  own score / median {agg(f"U_rel_{nm}"):.2f}  group score / median {agg(f"G_rel_{nm}"):.2f}')
u3 = agg('U_rel_d3p'); u0 = agg('U_rel_d0'); g3 = agg('G_rel_d3p'); g0 = agg('G_rel_d0')   # review F2: median over tokens with 3+ copies
split = (u3 / u0 < 0.5) and (g3 / g0 >= 0.8)
P(f'  RULE (own score of 3+ copies < 0.5x no-copy and group score >= 0.8x): {"splitting is strong -> fade on groups of similar tokens" if split else "no strong splitting -> fade per token"}  (own {u3 / u0:.2f}, group {g3 / g0:.2f})')
P('\n4. Frame-change peaks vs window closings (k = 2; units = (video, layer, KV head))')
cr = np.array([p['close_ratio'] for p in peaks_rows]); n95 = np.array([p['null_p95'] for p in peaks_rows])
P(f'  closing rate at peaks / elsewhere: median {np.median(cr):.2f}; shifted-peak control 95th pct median {np.median(n95):.2f}; units above it {int((cr > n95).sum())}/{len(cr)}')
surp = np.median(cr) >= 1.5 and (cr > n95).mean() >= 0.5
P(f'  RULE (ratio >= 1.5 and above the shifted control in >= half the units): surprise peaks {"add a distinct signal -> keep as an X candidate" if surp else "do not add much -> drop from X candidates"}')
P('\n5. REFOCUS-style focusing and early-stream inflation')
P(f'  rank correlation with the current score {agg("rho_RF_vs_U"):.3f}; top-half overlap {agg("top50_RF_vs_U"):.3f}')
P(f'  first-tenth / later median score: current {agg("early_infl_U"):.2f}, REFOCUS {agg("early_infl_RF"):.2f}, even-share units {agg("early_infl_Ueven"):.2f}')
rf = agg('top50_RF_vs_U') < 0.8 or (agg('early_infl_U') > 1.5 and agg('early_infl_RF') < 1.2)
P(f'  RULE (overlap < 0.8, or inflation > 1.5 removed to < 1.2): REFOCUS {"goes into T009b as a scoring variant" if rf else "changes little -> leave out"}')
P('\n6. T012 screening of X candidates (top-half overlap with the current score; with its own random-length control)')
scr = {}
for nm in ('fade', 'halflife', 'rank_settles', 'per_head', 'other_content'):
    ov, orc, vr, ln_ = agg(f'X_{nm}_top50'), agg(f'X_{nm}_rand_top50'), agg(f'X_{nm}_vs_rand'), agg(f'X_{nm}_len'); scr[nm] = dict(top50=ov, rand_top50=orc, vs_rand=vr, mean_len=ln_)
    if nm == 'per_head':   # same length for every token of a head: test instead that heads differ (IQR of X_h over units >= 2 s)
        lh = sorted({(r_['layer'], r_['head']) for r_ in rows}); xs = [np.median([r_['per_head_X'] for r_ in rows if (r_['layer'], r_['head']) == u]) for u in lh]   # review F3: per (layer, head), median over videos
        q1_, q3_ = np.percentile(xs, [25, 75]); scr[nm]['X_h_iqr'] = float(q3_ - q1_); keep = ov < 0.9 and (q3_ - q1_) >= 2
    else: keep = ov < 0.9 and vr < 0.9
    scr[nm]['to_T009b'] = bool(keep)
    lab = nm if nm != 'other_content' else 'other_content*'
    P(f'  {lab:14s} mean window {ln_:5.2f} s  overlap with current {ov:.3f}  with its random-length control {vr:.3f}  (random vs current {orc:.3f})  -> {"candidate" if keep else "not selected"}')
grid = {f'w{N}': agg(f'G_w{N}_top50') for N in (1, 2, 4, 8)}
P('  T004 grid (fixed windows): top-half overlap with the current score ' + '  '.join(f'{k} {x:.3f}' for k, x in grid.items()))
P('  RULE (fixed 2026-12-05): a grid point with overlap >= 0.95 ranks tokens almost like the current method -> may be dropped from T004;')
P('  w16 cannot be simulated (tokens are not logged after they leave the recent window) and stays in T004.')
scr['_grid'] = {k: dict(top50=x, drop=bool(x >= 0.95)) for k, x in grid.items()}
sel = sorted([n for n in scr if not n.startswith('_') and scr[n]['to_T009b']], key=lambda n: scr[n]['top50'])[:3]; P(f'  to T009b: {sel or "none"}')
P('  RULE (fixed 2026-12-05): candidate if overlap with current < 0.9 (it changes the ranking) and overlap with its own random-length control')
P('  < 0.9 (which token gets which length matters); per_head instead needs head windows to differ (IQR >= 2 s). At most the 3 lowest')
P('  overlaps go to T009b. Overlap says nothing about accuracy: T009b decides.')
P('  * other_content: same-cell attention removed, within the recent window only (logs stop at exit), not the full-life rule of T012 (review F6).')
json.dump(dict(rows=rows, peaks=peaks_rows, decisions=dict(k=K, per_token=bool(spread_ok), differs=bool(diff_ok), group_fade=bool(split), surprise=bool(surp), refocus=bool(rf)), screening=scr),
          open(f'{D}/summary.json', 'w'), default=float)
try:
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    v, li, ratio, ln = curves[0]; fig, ax = plt.subplots(figsize=(7, 4))
    for i in range(min(12, len(ratio))): ax.plot(np.arange(1, ratio.shape[1] + 1), ratio[i], lw=1)
    ax.axhline(1, ls='--', c='k'); ax.set_yscale('log'); ax.set_xlabel('seconds since arrival'); ax.set_ylabel('attention / even share'); ax.set_title(f'{v} layer {li}: 12 tokens'); fig.savefig(f'{D}/fig1_curves.png', dpi=120, bbox_inches='tight')
    fig, ax = plt.subplots(figsize=(6, 4)); ax.hist(np.concatenate([c[3] for c in curves]), bins=np.arange(0, 17) - 0.5); ax.set_xlabel(f'window length (s), k = 2'); ax.set_ylabel('tokens'); fig.savefig(f'{D}/fig2_lengths.png', dpi=120, bbox_inches='tight')
    fig, ax = plt.subplots(figsize=(6, 4)); xs = ['0', '1-2', '3-5', '6+']
    ax.plot(xs, [agg(f'U_rel_{n}') for n in ('d0', 'd1_2', 'd3_5', 'd6p')], 'o-', label='own score'); ax.plot(xs, [agg(f'G_rel_{n}') for n in ('d0', 'd1_2', 'd3_5', 'd6p')], 's-', label='group score')
    ax.set_xlabel('near-identical copies (cos > 0.9)'); ax.set_ylabel('median / overall median'); ax.legend(); fig.savefig(f'{D}/fig3_copies.png', dpi=120, bbox_inches='tight')
    fig, ax = plt.subplots(figsize=(6, 4)); ax.scatter(n95, cr); m_ = max(cr.max(), n95.max()) * 1.05; ax.plot([0, m_], [0, m_], 'k--'); ax.set_xlabel('shifted-peak control, 95th pct'); ax.set_ylabel('closing rate at peaks / elsewhere'); fig.savefig(f'{D}/fig4_peaks.png', dpi=120, bbox_inches='tight')
except ImportError: P('(matplotlib missing: no figures)')
