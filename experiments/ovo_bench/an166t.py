"""ovo-166 / T012 screen at what memory keeps (CPU, read-only). Rule written in tasks/T012_x_candidates_screening.md on 2026-12-07
before this ran: per (video, layer, KV head) unit, compare the top 7,168 / (unit's tokens) of each score (memory keeps 8,192 - 1,024
recent entries per layer); median over units. Test 1: overlap with the current score < 0.9. Test 2: overlap with the rule's own
shuffled-length copy < 0.9 (other_content: same-cell attention shuffled across tokens, as in an166). per_head: head lengths IQR >= 2 s.
At most the 3 lowest test-1 overlaps go to T009b. T004 grid: overlap >= 0.95 -> may be dropped.
Rules are copied unchanged from an166.py (fade, halflife, rank_settles, per_head, other_content) and an166s.py (surprise, surprise_or_fade).
Also printed, for reading only: overlap of the rule with the fixed window of its own mean length (rounded).
Usage: python an166t.py [results/r166]   (writes screening_keepcut.json into the same folder)"""
import sys, os, json, glob
import numpy as np
D = sys.argv[1] if len(sys.argv) > 1 else 'results/r166'
GRACE = 2; RNG = np.random.default_rng(3); KEEP = 8192 - 1024

def first_close(below, life, k):   # copied unchanged from an166.py
    T, A = below.shape; b = below.copy(); b[np.arange(A)[None] >= life[:, None]] = True
    ok = np.ones((T, A), bool)
    for s in range(k): ok[:, :A - s] &= b[:, s:]; ok[:, A - s:] &= True
    ok[:, :GRACE] = False; ok &= np.arange(A)[None] < life[:, None]
    has = ok.any(1); first = np.where(has, ok.argmax(1), life)
    return first

def top_overlap(x, y, frac):
    n = max(1, int(len(x) * frac)); a = set(np.argsort(-x)[:n]); b = set(np.argsort(-y)[:n]); return len(a & b) / n

RULES = ('fade', 'halflife', 'rank_settles', 'per_head', 'surprise', 'surprise_or_fade')
rows = []
files = sorted(glob.glob(f'{D}/*.npz')); assert files, f'no npz in {D}'
for fz in files:
    v = os.path.basename(fz)[:-4]; Z = np.load(fz); M = json.load(open(f'{D}/{v}.json'))
    arr, ext, cell, CHG = Z['arr'], Z['ext'], Z['cell'], Z['CHG']; nC = M['nC']
    c = np.nan_to_num(CHG, nan=-1); thr = np.quantile(c[c >= 0], 0.9) if (c >= 0).any() else np.inf; pk = np.sort(np.nonzero(c >= thr)[0])
    for li in M['store_layers']:
        A_all = Z[f'L{li}_A'].astype(np.float32); EV = Z[f'L{li}_EV']; NKV = A_all.shape[0]
        for h in range(NKV):
            t = np.nonzero((ext >= 0) & (cell >= 0))[0]; life = (ext[t] - arr[t]).astype(int); n = len(t); f = min(1.0, KEEP / n)
            A = np.nan_to_num(A_all[h, t]); Amax = A.shape[1]
            ages = np.arange(1, Amax + 1)[None]; ch = np.minimum(arr[t][:, None] + ages, nC - 1)
            ratio = np.where(ages <= life[:, None], A / EV[ch], np.nan); below = np.nan_to_num(ratio, nan=0.0) < 1
            U = Z[f'L{li}_U'][h, t].astype(np.float64); SC = Z[f'L{li}_SC'][h, t].astype(np.float64)
            Af = A * (np.arange(Amax)[None] < life[:, None]); cum = np.cumsum(Af, 1); grp = arr[t]
            def score_to(ln_): return cum[np.arange(len(ln_)), np.clip(ln_ - 1, 0, Amax - 1)] * (ln_ > 0)
            cand = {}
            cand['fade'] = first_close(below, life, 2)
            peak = np.maximum.accumulate(Af, 1); cand['halflife'] = first_close(Af < 0.5 * peak, life, 2)
            pct = np.zeros_like(cum); gs = np.bincount(grp, minlength=nC); st0 = np.concatenate([[0], np.cumsum(gs)[:-1]])
            for a in range(Amax):
                od = np.lexsort((cum[:, a], grp)); rk = np.empty(len(od)); rk[od] = np.arange(len(od)) - st0[grp[od]]
                pct[:, a] = rk / np.maximum(gs[grp] - 1, 1)
            settle = np.zeros_like(below); settle[:, 1:] = np.abs(np.diff(pct, axis=1)) < 0.05
            cand['rank_settles'] = first_close(settle, life, 2)
            early = arr[t] < 0.2 * nC; Xh = int(np.median(cand['fade'][early])) if early.any() else int(np.median(cand['fade']))
            cand['per_head'] = np.minimum(np.full(n, max(Xh, GRACE + 1)), life)
            i = np.searchsorted(pk, arr[t] + GRACE + 1); has = i < len(pk)
            p = np.where(has, pk[np.minimum(i, max(len(pk) - 1, 0))] if len(pk) else 0, 10 ** 9)
            cand['surprise'] = np.minimum(p - arr[t] - 1, life).astype(int); cand['surprise_or_fade'] = np.minimum(cand['surprise'], cand['fade'])
            r = dict(video=v, layer=li, head=h, n_tok=n, keep_frac=f, per_head_X=Xh)
            for nm, ln_ in cand.items():
                fs_ = score_to(ln_); fr_ = score_to(np.minimum(RNG.permutation(ln_), life))
                fx_ = score_to(np.minimum(np.full(n, max(1, int(round(np.mean(ln_))))), life))
                r[f'{nm}_len'] = float(np.mean(ln_)); r[f'{nm}_ov'] = top_overlap(fs_, U, f); r[f'{nm}_vs_shuf'] = top_overlap(fs_, fr_, f)
                r[f'{nm}_shuf_ov'] = top_overlap(fr_, U, f); r[f'{nm}_vs_fixed'] = top_overlap(fs_, fx_, f)
            oc = np.maximum(U - SC, 0); oc_r = np.maximum(U - RNG.permutation(SC), 0)
            r['other_content_len'] = float(np.mean(life)); r['other_content_ov'] = top_overlap(oc, U, f)
            r['other_content_vs_shuf'] = top_overlap(oc, oc_r, f); r['other_content_shuf_ov'] = top_overlap(oc_r, U, f); r['other_content_vs_fixed'] = np.nan
            for N in (1, 2, 4, 8): r[f'w{N}_ov'] = top_overlap(score_to(np.minimum(np.full(n, N), life)), U, f)
            rows.append(r)

def agg(key): return float(np.nanmedian([r[key] for r in rows]))
out = []; P = lambda s: (print(s), out.append(s))
P(f'videos {len(files)}, units {len(rows)}; cut = top 7168/tokens per unit (median {agg("keep_frac"):.4f}); median over units')
P(f'  {"rule":17s} {"mean win":>8s} {"vs current":>10s} {"vs own shuffle":>14s} {"shuffle vs current":>18s} {"vs fixed of same mean":>21s}  decision')
scr = {}
for nm in RULES + ('other_content',):
    ov, vs, so, vf, ln_ = agg(f'{nm}_ov'), agg(f'{nm}_vs_shuf'), agg(f'{nm}_shuf_ov'), agg(f'{nm}_vs_fixed'), agg(f'{nm}_len')
    if nm == 'per_head':
        hx = [r['per_head_X'] for r in rows]; iqr = float(np.subtract(*np.percentile(hx, [75, 25]))); ok = ov < 0.9 and iqr >= 2
        note = f'head IQR {iqr:.1f} s'
    else:
        ok = ov < 0.9 and vs < 0.9; note = ''
    scr[nm] = dict(ov=ov, vs_shuf=vs, shuf_ov=so, vs_fixed=vf, mean_len=ln_, passes=bool(ok))
    P(f'  {nm:17s} {ln_:7.2f}s {ov:10.3f} {vs:14.3f} {so:18.3f} {vf:21.3f}  {"passes" if ok else "fails"} {note}')
sel = sorted([n for n in scr if scr[n]['passes']], key=lambda n: scr[n]['ov'])[:3]
P(f'  to T009b (at most 3, lowest overlap first): {sel or "none"}')
grid = {f'w{N}': agg(f'w{N}_ov') for N in (1, 2, 4, 8)}
P('  T004 grid, overlap with current: ' + '  '.join(f'{k} {x:.3f}{" (may drop)" if x >= 0.95 else ""}' for k, x in grid.items()))
P('RULE (T012, 2026-12-07): test 1 < 0.9 and test 2 < 0.9 at the keep cut; per_head: IQR >= 2 s; grid drop if >= 0.95.')
json.dump(dict(rows=rows, screening=scr, to_T009b=sel, grid=grid, printed=out), open(f'{D}/screening_keepcut.json', 'w'), indent=1)
