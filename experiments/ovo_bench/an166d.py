"""ovo-166 add-on (CPU, read-only, descriptive; asked 2026-12-07 after the T012 screen): (1) how the current score U is spread over a
video's tokens, per (video, layer, KV head); (2) the T012 / T004 overlaps recomputed at tighter cuts than the top half: top 10% and the
store-sized cut (7,168 = 8,192 - 1,024 recent entries, divided by the unit's token count). The top-half rule of T012 was fixed before the
run; tighter cuts here are exploratory and do not change that rule on their own. Chance overlap at a cut = the cut fraction.
Usage: python an166d.py [results/r166]   (writes score_dist.json and fig5_score_dist.png into the same folder)"""
import sys, os, json, glob
import numpy as np
D = sys.argv[1] if len(sys.argv) > 1 else 'results/r166'
GRACE = 2; RNG = np.random.default_rng(2); KEEP = 8192 - 1024

def first_close(below, life, k):   # copied unchanged from an166.py
    T, A = below.shape; b = below.copy(); b[np.arange(A)[None] >= life[:, None]] = True
    ok = np.ones((T, A), bool)
    for s in range(k): ok[:, :A - s] &= b[:, s:]; ok[:, A - s:] &= True
    ok[:, :GRACE] = False; ok &= np.arange(A)[None] < life[:, None]
    has = ok.any(1); first = np.where(has, ok.argmax(1), life)
    return first

def top_overlap(x, y, frac):
    n = max(1, int(len(x) * frac)); a = set(np.argsort(-x)[:n]); b = set(np.argsort(-y)[:n]); return len(a & b) / n

rows = []; pooled = []
files = sorted(glob.glob(f'{D}/*.npz')); assert files, f'no npz in {D}'
for fz in files:
    v = os.path.basename(fz)[:-4]; Z = np.load(fz); M = json.load(open(f'{D}/{v}.json'))
    arr, ext, cell, CHG = Z['arr'], Z['ext'], Z['cell'], Z['CHG']; nC = M['nC']
    c = np.nan_to_num(CHG, nan=-1); thr = np.quantile(c[c >= 0], 0.9) if (c >= 0).any() else np.inf; pk = np.sort(np.nonzero(c >= thr)[0])
    for li in M['store_layers']:
        A_all = Z[f'L{li}_A'].astype(np.float32); EV = Z[f'L{li}_EV']; NKV = A_all.shape[0]
        for h in range(NKV):
            t = np.nonzero((ext >= 0) & (cell >= 0))[0]; life = (ext[t] - arr[t]).astype(int)
            A = np.nan_to_num(A_all[h, t]); Amax = A.shape[1]
            ages = np.arange(1, Amax + 1)[None]; ch = np.minimum(arr[t][:, None] + ages, nC - 1)
            ratio = np.where(ages <= life[:, None], A / EV[ch], np.nan); below = np.nan_to_num(ratio, nan=0.0) < 1
            U = Z[f'L{li}_U'][h, t].astype(np.float64); n = len(U)
            # (1) distribution of U
            s = np.sort(U)[::-1]; tot = s.sum() or 1e-12; med = np.median(U) or 1e-12
            r = dict(video=v, layer=li, head=h, n_tok=n, store_cut=min(1.0, KEEP / n))
            for f in (0.001, 0.01, 0.02, 0.1, 0.5): r[f'mass_top{f}'] = float(s[:max(1, int(n * f))].sum() / tot)
            for q in (10, 25, 75, 90, 99, 99.9): r[f'q{q}_over_med'] = float(np.percentile(U, q) / med)
            r['max_over_med'] = float(s[0] / med); r['zero_share'] = float(np.mean(U <= 0))
            r[f'mass_store'] = float(s[:max(1, int(n * r['store_cut']))].sum() / tot)
            pooled.append(RNG.choice(np.log10(np.maximum(U, 1e-12) / med), size=min(n, 20000), replace=False))
            # (2) overlaps at three cuts
            Af = A * (np.arange(Amax)[None] < life[:, None]); cum = np.cumsum(Af, 1)
            def score_to(ln_): return cum[np.arange(len(ln_)), np.clip(ln_ - 1, 0, Amax - 1)] * (ln_ > 0)
            i = np.searchsorted(pk, arr[t] + GRACE + 1); has = i < len(pk)
            p = np.where(has, pk[np.minimum(i, max(len(pk) - 1, 0))] if len(pk) else 0, 10 ** 9)
            surp = np.minimum(p - arr[t] - 1, life).astype(int); fade = first_close(below, life, 2)
            peak = np.maximum.accumulate(Af, 1); half = first_close(Af < 0.5 * peak, life, 2)
            sc = {f'w{N}': score_to(np.minimum(np.full(n, N), life)) for N in (1, 2, 4)}
            sc.update(fade=score_to(fade), fade_shuffled=score_to(np.minimum(RNG.permutation(fade), life)), halflife=score_to(half),
                      surprise=score_to(surp), surprise_shuffled=score_to(np.minimum(RNG.permutation(surp), life)))
            for cut_nm, f in (('half', 0.5), ('top10', 0.1), ('store', r['store_cut'])):
                for nm, x in sc.items(): r[f'ov_{cut_nm}_{nm}'] = top_overlap(x, U, f)
                r[f'ov_{cut_nm}_fade_vs_shuf'] = top_overlap(sc['fade'], sc['fade_shuffled'], f)
                r[f'ov_{cut_nm}_surprise_vs_shuf'] = top_overlap(sc['surprise'], sc['surprise_shuffled'], f)
            rows.append(r)

def agg(key): return float(np.nanmedian([r[key] for r in rows]))
out = []; P = lambda s: (print(s), out.append(s))
P(f'videos {len(files)}, units {len(rows)}; median over units')
P(f'tokens per unit: median {agg("n_tok"):.0f}; store-sized cut = 7168 / tokens: median {agg("store_cut"):.4f} '
  f'(range {min(r["store_cut"] for r in rows):.4f}-{max(r["store_cut"] for r in rows):.4f})')
P('\n(1) Current score spread (U / median U)')
P('  ' + '  '.join(f'p{q} {agg(f"q{q}_over_med"):.2f}' for q in (10, 25, 75, 90, 99, 99.9)) + f'  max {agg("max_over_med"):.0f}  zero share {agg("zero_share"):.3f}')
P('  share of the total score held by the top ' + '  '.join(f'{f*100:g}%: {agg(f"mass_top{f}"):.3f}' for f in (0.001, 0.01, 0.02, 0.1, 0.5))
  + f'  store-sized cut: {agg("mass_store"):.3f}')
P('\n(2) Overlap with the current score at three cuts (chance = cut fraction)')
names = ['w1', 'w2', 'w4', 'fade', 'fade_shuffled', 'halflife', 'surprise', 'surprise_shuffled', 'fade_vs_shuf', 'surprise_vs_shuf']
P(f'  {"rule":20s} {"top half":>9s} {"top 10%":>9s} {"store cut":>10s}')
for nm in names: P(f'  {nm:20s} {agg(f"ov_half_{nm}"):9.3f} {agg(f"ov_top10_{nm}"):9.3f} {agg(f"ov_store_{nm}"):10.3f}')
P('  (*_vs_shuf rows: the rule against its own shuffled-length copy, i.e. T012 test 2, not against the current score)')
json.dump(dict(rows=rows, printed=out), open(f'{D}/score_dist.json', 'w'), indent=1)
try:
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    x = np.concatenate(pooled); fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].hist(x[np.isfinite(x)], bins=120, range=(-3, 2.5)); ax[0].set_xlabel('log10(score / unit median)'); ax[0].set_ylabel('tokens (sample)')
    ax[0].set_title('Current score, all units pooled')
    for r_ in rows[::6]:
        fr = np.array([0.001, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0]); m = [r_.get(f'mass_top{f}', np.nan) for f in fr]; m[-1] = 1.0
        ax[1].plot(fr[[0, 1, 2, 4, 6, 7]] * 100, np.array(m)[[0, 1, 2, 4, 6, 7]], alpha=.4)
    fe = np.logspace(-3, 0, 60); ax[1].plot(fe * 100, fe, 'k--', label='equal scores')   # fixed 2026-12-07: was a straight line on the log axis; ax[1].set_xscale('log'); ax[1].set_xlabel('top % of tokens')
    ax[1].set_ylabel('share of total score'); ax[1].legend(); ax[1].set_title('How concentrated the score is (every 6th unit)')
    fig.tight_layout(); fig.savefig(f'{D}/fig5_score_dist.png', dpi=110)
except ImportError:
    pass
