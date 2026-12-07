"""ovo-166 / T012 screen on the replayed memory (CPU, read-only). Rule written in tasks/T012_x_candidates_screening.md on 2026-12-07
before this ran. Per (video, layer, KV head) unit, the store is replayed chunk by chunk for each rule's score: tokens leaving the recent
window at chunk k compete with the stored ones and the top N(k) stay, N(k) = the number stored after chunk k in the logged run (from
ext and DROP); a dropped token never returns (as in m166.py stream166). Candidates = all tokens that left the recent window.
Check: replaying the current score U must reproduce the logged DROP for >= 99.9% of tokens in every unit.
Decides: memory at the end of the video (LVBench questions read the final memory). Reported alongside: mean over 5-min checkpoints
(every 300 chunks) after the current score's first drop.
Rule lengths copied unchanged from an166.py (fade, halflife, rank_settles, per_head, other_content) and an166s.py (surprise, surprise_or_fade).
Usage: python an166r.py [results/r166] [max_videos]   (writes screening_replay.json, or smoke_screening_replay.json when max_videos is given)"""
import sys, os, json, glob
import numpy as np
D = sys.argv[1] if len(sys.argv) > 1 else 'results/r166'
MAXV = int(sys.argv[2]) if len(sys.argv) > 2 else 10 ** 9
GRACE = 2; RNG = np.random.default_rng(4); CP = 300

def first_close(below, life, k):   # copied unchanged from an166.py
    T, A = below.shape; b = below.copy(); b[np.arange(A)[None] >= life[:, None]] = True
    ok = np.ones((T, A), bool)
    for s in range(k): ok[:, :A - s] &= b[:, s:]; ok[:, A - s:] &= True
    ok[:, :GRACE] = False; ok &= np.arange(A)[None] < life[:, None]
    has = ok.any(1); first = np.where(has, ok.argmax(1), life)
    return first

def replay(score, ex, cap, nC, cps):
    """returns (drop chunk per token, -1 = stored at the end; {checkpoint: stored token indices}); indices are into score/ex."""
    order = np.argsort(ex, kind='stable'); bnd = np.searchsorted(ex[order], np.arange(nC + 1))
    drop = np.full(len(ex), -1, np.int64); st = np.zeros(0, np.int64); rec = {}
    for k in range(nC):
        new = order[bnd[k]:bnd[k + 1]]; ids = np.concatenate([st, new]) if len(new) else st; c = int(cap[k])
        if len(ids) > c:
            keep = np.argpartition(-score[ids], c - 1)[:c] if c > 0 else np.zeros(0, np.int64)
            m = np.ones(len(ids), bool); m[keep] = False; drop[ids[m]] = k; st = ids[keep]
        else:
            st = ids
        if k in cps: rec[k] = np.sort(st)
    return drop, rec

def common(a, b): return len(np.intersect1d(a, b, assume_unique=True)) / max(len(b), 1)

rows = []
files = sorted(glob.glob(f'{D}/*.npz'))[:MAXV]; assert files, f'no npz in {D}'
for fz in files:
    v = os.path.basename(fz)[:-4]; Z = np.load(fz); M = json.load(open(f'{D}/{v}.json'))
    arr, ext, cell, CHG = Z['arr'], Z['ext'], Z['cell'], Z['CHG']; nC = M['nC']
    c = np.nan_to_num(CHG, nan=-1); thr = np.quantile(c[c >= 0], 0.9) if (c >= 0).any() else np.inf; pk = np.sort(np.nonzero(c >= thr)[0])
    cps = set(range(CP - 1, nC, CP)) | {nC - 1}
    for li in M['store_layers']:
        A_all = Z[f'L{li}_A'].astype(np.float32); EV = Z[f'L{li}_EV']; NKV = A_all.shape[0]
        for h in range(NKV):
            t = np.nonzero(ext >= 0)[0]; ex = ext[t].astype(np.int64); life = (ext[t] - arr[t]).astype(int); n = len(t)
            dr = Z[f'L{li}_DROP'][h, t].astype(np.int64)
            cap = np.cumsum(np.bincount(ex, minlength=nC)[:nC]) - np.cumsum(np.bincount(dr[dr >= 0], minlength=nC)[:nC])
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
            scores = {}
            for nm, ln_ in cand.items():
                scores[nm] = (score_to(ln_), score_to(np.minimum(RNG.permutation(ln_), life)), float(np.mean(ln_)))
            scores['other_content'] = (np.maximum(U - SC, 0), np.maximum(U - RNG.permutation(SC), 0), float(np.mean(life)))
            for N in (1, 2, 4, 8): scores[f'w{N}'] = (score_to(np.minimum(np.full(n, N), life)), None, float(N))
            # replay of the current score: check against the logged drops
            d0, R0 = replay(U, ex, cap, nC, cps)
            first_drop = int(d0[d0 >= 0].min()) if (d0 >= 0).any() else nC
            mid = [k for k in sorted(cps) if k != nC - 1 and k >= first_drop]
            r = dict(video=v, layer=li, head=h, n_tok=n, n_nonvisual=int((cell[t] < 0).sum()), stored_end=int(cap[-1]), per_head_X=Xh,
                     drop_match=float(np.mean(d0 == dr)), n_mid=len(mid), first_drop_min=first_drop / 60)
            for nm, (s_, sh_, ml) in scores.items():
                _, R = replay(s_, ex, cap, nC, cps); r[f'{nm}_len'] = ml
                r[f'{nm}_end'] = common(R[nC - 1], R0[nC - 1]); r[f'{nm}_mid'] = float(np.mean([common(R[k], R0[k]) for k in mid])) if mid else np.nan
                if sh_ is not None:
                    _, Rs = replay(sh_, ex, cap, nC, cps)
                    r[f'{nm}_end_vs_shuf'] = common(R[nC - 1], Rs[nC - 1]); r[f'{nm}_mid_vs_shuf'] = float(np.mean([common(R[k], Rs[k]) for k in mid])) if mid else np.nan
                    r[f'{nm}_shuf_end'] = common(Rs[nC - 1], R0[nC - 1])
            rows.append(r)
    print(f'{v}: done ({len(rows)} units)', flush=True)

def agg(key): return float(np.nanmedian([r[key] for r in rows]))
out = []; P = lambda s: (print(s), out.append(s))
dm = [r['drop_match'] for r in rows]; ok_replay = min(dm) >= 0.999
P(f'\nvideos {len(files)}, units {len(rows)}; median over units')
P(f'CHECK replay of the current score vs logged drops: min share matching {min(dm):.5f}, median {np.median(dm):.5f} -> {"pass" if ok_replay else "FAIL: nothing below is decided"}')
P(f'tokens per unit (left the recent window) median {agg("n_tok"):.0f}, of them non-visual {agg("n_nonvisual"):.0f}; stored at the end {agg("stored_end"):.0f}; '
  f'first drop at {agg("first_drop_min"):.1f} min; 5-min checkpoints after it: median {agg("n_mid"):.0f}')
P('share of stored tokens in common (1.0 = same memory)')
P(f'  {"rule":17s} {"mean win":>8s} | {"END: vs current":>15s} {"vs own shuffle":>14s} {"shuffle vs cur":>14s} | {"5-MIN AVG: vs cur":>17s} {"vs own shuffle":>14s} | decision (end)')
scr = {}
for nm in ('fade', 'halflife', 'rank_settles', 'per_head', 'other_content', 'surprise', 'surprise_or_fade'):
    e, es, sc_, m_, ms = agg(f'{nm}_end'), agg(f'{nm}_end_vs_shuf'), agg(f'{nm}_shuf_end'), agg(f'{nm}_mid'), agg(f'{nm}_mid_vs_shuf')
    if nm == 'per_head':
        hx = [r_['per_head_X'] for r_ in rows]; iqr = float(np.subtract(*np.percentile(hx, [75, 25]))); ok = e < 0.9 and iqr >= 2; note = f' (head IQR {iqr:.1f} s)'
    else:
        ok = e < 0.9 and es < 0.9; note = ''
    ok = ok and ok_replay
    scr[nm] = dict(end=e, end_vs_shuf=es, shuf_end=sc_, mid=m_, mid_vs_shuf=ms, mean_len=agg(f'{nm}_len'), passes=bool(ok))
    P(f'  {nm:17s} {agg(f"{nm}_len"):7.2f}s | {e:15.3f} {es:14.3f} {sc_:14.3f} | {m_:17.3f} {ms:14.3f} | {"passes" if ok else "fails"}{note}')
sel = sorted([k for k in scr if scr[k]['passes']], key=lambda k: scr[k]['end'])[:3]
P(f'  to T009b (at most 3, lowest end overlap first): {sel or "none"}')
grid = {f'w{N}': dict(end=agg(f'w{N}_end'), mid=agg(f'w{N}_mid')) for N in (1, 2, 4, 8)}
P('  T004 grid, vs current  end: ' + '  '.join(f'{k} {g["end"]:.3f}{" (may drop)" if g["end"] >= 0.95 else ""}' for k, g in grid.items())
  + '   5-min avg: ' + '  '.join(f'{k} {g["mid"]:.3f}' for k, g in grid.items()))
P('RULE (T012, 2026-12-07): replay check >= 0.999; at the end, vs current < 0.9 and vs own shuffle < 0.9; per_head IQR >= 2 s; grid drop >= 0.95.')
json.dump(dict(rows=rows, screening=scr, to_T009b=sel, grid=grid, replay_ok=ok_replay, printed=out), open(f'{D}/' + ('smoke_' if MAXV < 10 ** 9 else '') + 'screening_replay.json', 'w'), indent=1)
