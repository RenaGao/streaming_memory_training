"""ovo-166 / T012 add-on (CPU, read-only): screens the "surprise peak" window rule on the T009 logs (results/r166), with the rule and
thresholds written in tasks/T012_x_candidates_screening.md on 2026-12-07 before this ran. an166.py is left as run.
Rule: a token's window ends just before the first frame-change peak at least 3 s after it arrived (counted ages 1 .. p-arr-1, so at
least 2 s, the same grace as an166). Peak = chunk whose frame change CHG is in the video's top 10% (same peaks as T009 rule 4).
Variant "surprise or fade": whichever closes first (fade = 2 s in a row below the even share, as in an166).
Sanity row: fade is recomputed here and must match an166's top-half overlap with the current score (0.978).
Usage: python an166s.py [results/r166]   (writes screening_surprise.json into the same folder)"""
import sys, os, json, glob
import numpy as np
D = sys.argv[1] if len(sys.argv) > 1 else 'results/r166'
GRACE = 2; RNG = np.random.default_rng(1)

def first_close(below, life, k):   # copied unchanged from an166.py
    T, A = below.shape; b = below.copy(); b[np.arange(A)[None] >= life[:, None]] = True
    ok = np.ones((T, A), bool)
    for s in range(k): ok[:, :A - s] &= b[:, s:]; ok[:, A - s:] &= True
    ok[:, :GRACE] = False; ok &= np.arange(A)[None] < life[:, None]
    has = ok.any(1); first = np.where(has, ok.argmax(1), life)
    return first

def top_overlap(x, y, frac=0.5):   # copied unchanged from an166.py
    n = max(1, int(len(x) * frac)); a = set(np.argsort(-x)[:n]); b = set(np.argsort(-y)[:n]); return len(a & b) / n

rows = []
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
            U = Z[f'L{li}_U'][h, t].astype(np.float64)
            Af = A * (np.arange(Amax)[None] < life[:, None]); cum = np.cumsum(Af, 1)
            def score_to(ln_): return cum[np.arange(len(ln_)), np.clip(ln_ - 1, 0, Amax - 1)] * (ln_ > 0)
            def rand_len(ln_): return np.minimum(RNG.permutation(ln_), life)
            i = np.searchsorted(pk, arr[t] + GRACE + 1); has = i < len(pk)
            p = np.where(has, pk[np.minimum(i, max(len(pk) - 1, 0))] if len(pk) else 0, 10 ** 9)
            surp = np.minimum(p - arr[t] - 1, life).astype(int)
            fade = first_close(below, life, 2)
            cand = dict(fade=fade, surprise=surp, surprise_or_fade=np.minimum(surp, fade))
            r = dict(video=v, layer=li, head=h, n_tok=len(t), cut_by_peak=float(np.mean(surp < life)))
            for nm, ln_ in cand.items():
                fs_ = score_to(ln_); fr_ = score_to(rand_len(ln_))
                r[f'{nm}_len'] = float(np.mean(ln_)); r[f'{nm}_top50'] = top_overlap(fs_, U)
                r[f'{nm}_rand_top50'] = top_overlap(fr_, U); r[f'{nm}_vs_rand'] = top_overlap(fs_, fr_)
            rows.append(r)

def agg(key): return float(np.nanmedian([r[key] for r in rows]))
out = []; P = lambda s: (print(s), out.append(s))
P(f'videos {len(files)}, (video, layer, KV head) units {len(rows)}; values = median over units')
P(f'share of tokens whose window is cut by a peak (surprise rule): {agg("cut_by_peak"):.3f}')
scr = {}
for nm in ('fade', 'surprise', 'surprise_or_fade'):
    ov, vr, orc, ln_ = agg(f'{nm}_top50'), agg(f'{nm}_vs_rand'), agg(f'{nm}_rand_top50'), agg(f'{nm}_len')
    keep = nm != 'fade' and ov < 0.9 and vr < 0.9
    scr[nm] = dict(top50=ov, vs_rand=vr, rand_top50=orc, mean_len=ln_, to_T009b=bool(keep))
    P(f'  {nm:17s} mean window {ln_:5.2f} s  overlap with current {ov:.3f}  with its random-length control {vr:.3f}  '
      f'(random vs current {orc:.3f})  -> {"sanity row (an166: 0.978)" if nm == "fade" else ("candidate" if keep else "not selected")}')
P('RULE (fixed 2026-12-07 in T012 before this ran): candidate if overlap with current < 0.9 and with its own random-length control < 0.9.')
json.dump(dict(rows=rows, screening=scr, printed=out), open(f'{D}/screening_surprise.json', 'w'), indent=1)
