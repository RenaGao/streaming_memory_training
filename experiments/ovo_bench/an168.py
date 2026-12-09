"""ovo-168 / T015 (2026-12-09, CPU, no GPU): what are the highest-scoring tokens of the later-use score, and where does their attention
come from? Reads the T009 log (results/r166/<video>.npz/.json, m166.py) and LVBench evidence spans (data/lvb_full_stream.jsonl, spans
<= 120 s as ovo-29). Unit = (video, store layer, KV head). Tokens: left the recent window (arr >= 0, ext >= 0). Groups by the token's
score U within its unit: top 1%, top 10%, 10-50%, bottom 50%. Rules: tasks/T015_top_score_tokens.md section 2 (written before the run).
Usage: python an168.py [results/r166] [--max_videos N]"""
import sys, os, json, glob, collections
import numpy as np
from scipy.stats import rankdata
D = sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith('--') else 'results/r166'
MAXV = int(sys.argv[sys.argv.index('--max_videos') + 1]) if '--max_videos' in sys.argv else 0
EVMAX = 120
Q = [json.loads(l) for l in open('data/lvb_full_stream.jsonl')]
EV = collections.defaultdict(list); WH = {}
for q in Q:
    v = os.path.basename(q['video_rel']).split('.')[0]; WH[v] = (q.get('w'), q.get('h'))
    if q.get('ev_a') is None or q.get('ev_b') is None: continue
    a, b = sorted([float(q['ev_a']), float(q['ev_b'])])
    if b - a <= EVMAX: EV[v].append((a, b))
def grid(n, w, h):
    pairs = [(r, n // r) for r in range(1, n + 1) if n % r == 0]
    asp = (w / h) if w and h else 16 / 9
    return min(pairs, key=lambda p: abs(np.log((p[1] / p[0]) / asp)))
def auroc(s, y):
    y = y.astype(bool); n1, n0 = y.sum(), (~y).sum()
    if n1 == 0 or n0 == 0: return np.nan
    r = rankdata(s); return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))
GROUPS = [('top 1%', 0.99, 1.01), ('top 10%', 0.90, 1.01), ('10-50%', 0.50, 0.90), ('bottom 50%', -0.01, 0.50)]
KEYS = ['text', 'text_before', 'text_after', 'top5_cells', 'border', 'age1', 'age1_2', 'age5p', 'same_spot', 'n9_med', 'copies3', 'chg_rel',
        'first10', 'evid_enrich']
rows = []; allunit = []; everywhere = []
files = sorted(glob.glob(f'{D}/*.npz')); files = [f for f in files if 'smoke' not in f]
if MAXV: files = files[:MAXV]
for f in files:
    v = os.path.basename(f)[:-4]; z = np.load(f); m = json.load(open(f[:-4] + '.json'))
    cell, arr, ext, CHG = z['cell'].astype(int), z['arr'], z['ext'], z['CHG']; nC = int(m['nC'])
    ok = (arr >= 0) & (ext >= 0); img = cell >= 0
    NCELL = int(cell.max()) + 1; R, C = grid(NCELL, *WH.get(v, (None, None)))
    rr, cc = np.where(img, cell // C, -1), np.where(img, cell % C, -1)
    border = img & ((rr == 0) | (rr == R - 1) | (cc == 0) | (cc == C - 1))
    # text before / after the frame within its chunk
    first_img = np.full(nC, np.iinfo(np.int64).max); np.minimum.at(first_img, arr[img & (arr >= 0)], np.where(img & (arr >= 0))[0])
    idx = np.arange(len(cell)); txt = (~img) & (arr >= 0)
    tb = txt & (idx < first_img[np.clip(arr, 0, nC - 1)]); ta = txt & ~tb
    ev = np.zeros(len(cell), bool)
    for a, b in EV.get(v, []):
        ev |= (arr >= int(np.floor(a))) & (arr < int(np.ceil(b)) + (1 if np.ceil(b) == np.floor(a) else 0))
    has_ev = len(EV.get(v, [])) > 0
    chg_rel = CHG / max(float(np.nanmedian(CHG)), 1e-12)   # chunk 0 has no previous frame (NaN)
    top1sets = []
    for L in m['store_layers']:
        U_, A_, SC_, N9_ = z[f'L{L}_U'], z[f'L{L}_A'], z[f'L{L}_SC'], z[f'L{L}_N9']
        for h in range(U_.shape[0]):
            U = U_[h]; A = np.nan_to_num(A_[h]); sel = np.where(ok)[0]; u = U[sel]
            pr = (rankdata(u, method='ordinal') - 0.5) / len(u)          # percentile of score within the unit
            top1sets.append(set(sel[pr >= 0.99].tolist()))
            base = dict(text=txt[sel].mean(), same_spot=SC_[h][sel].sum() / u.sum(), evid=ev[sel].mean() if has_ev else np.nan)
            allunit.append(dict(video=v, layer=L, head=h, **base,
                                auroc_ev=auroc(u[img[sel]], ev[sel][img[sel]]) if has_ev else np.nan))
            for g, lo, hi in GROUPS:
                s = sel[(pr > lo) & (pr <= hi)]; us = U[s]; si = s[img[s]]
                cnt = np.bincount(cell[si], minlength=NCELL); t5 = np.sort(cnt)[-5:].sum() / max(cnt.sum(), 1)
                r = dict(video=v, layer=L, head=h, group=g, n=len(s),
                         text=txt[s].mean(), text_before=tb[s].mean(), text_after=ta[s].mean(), top5_cells=t5,
                         border=border[si].mean() if len(si) else np.nan,
                         age1=A[s, 0].sum() / us.sum(), age1_2=A[s, :2].sum() / us.sum(), age5p=A[s, 4:].sum() / us.sum(),
                         same_spot=SC_[h][s].sum() / us.sum(), n9_med=float(np.median(N9_[h][s])),
                         chg_rel=float(np.nanmedian(chg_rel[arr[s]])), copies3=(N9_[h][s] >= 3).mean(), first10=(arr[s] < 0.1 * nC).mean(),
                         evid_enrich=(ev[s].mean() / base['evid']) if has_ev and base['evid'] > 0 else np.nan,
                         top5_cell_ids=np.argsort(cnt)[-5:][::-1].tolist())
                rows.append(r)
    everywhere.append(len(set.intersection(*top1sets)) / max(len(top1sets[0]), 1))
    print(f'{v}: done ({len(rows) // 4} units), grid {R}x{C}, evidence spans {len(EV.get(v, []))}', flush=True)
med = lambda g, k: float(np.nanmedian([r[k] for r in rows if r['group'] == g]))
amed = lambda k: float(np.nanmedian([r[k] for r in allunit]))
P = print
P(f'\nvideos {len(files)}, units {len(allunit)}; median over units; tokens = left the recent window (prefix and last 8 s excluded)')
P(f'all tokens: text share {amed("text"):.3f}, same-spot share of score {amed("same_spot"):.3f}, evidence share {amed("evid"):.4f} '
  f'(videos with a span <= {EVMAX} s: {sum(1 for v in set(r["video"] for r in allunit) if EV.get(v))}), AUROC of score for evidence (image tokens) {amed("auroc_ev"):.3f}')
P(f'  {"group":11s}' + ''.join(f'{k:>12s}' for k in KEYS))
for g, _, _ in GROUPS: P(f'  {g:11s}' + ''.join(f'{med(g, k):12.3f}' for k in KEYS))
P(f'  share of top-1% tokens (layer 3, head 0) that are top 1% in all 6 units: median over videos {np.median(everywhere):.3f}')
c5 = collections.Counter(c for r in rows if r['group'] == 'top 1%' for c in r['top5_cell_ids']); P('  most common top-5 cells of the top 1% (cell id: units): ' + ', '.join(f'{c}: {n}' for c, n in c5.most_common(8)))
t1, b50 = 'top 1%', 'bottom 50%'
dec = {
    'marker_position': bool(med(t1, 'text') >= 3 * amed('text') or med(t1, 'top5_cells') >= 0.20 or np.median(everywhere) >= 0.30),
    'static_copies': bool(med(t1, 'n9_med') >= 2 * max(med(b50, 'n9_med'), 1e-9) or med(t1, 'same_spot') >= 3 * amed('same_spot')),
    'early_only': bool(med(t1, 'age1_2') >= 0.8),
    'evidence': ('finds evidence' if med('top 10%', 'evid_enrich') >= 1.5 else 'does not find evidence' if med('top 10%', 'evid_enrich') <= 1.1 else 'in between')}
P('RULES (T015 section 2, written 2026-12-09 before the run):')
P(f'  marker / position tokens (top-1% text >= 3x all, or 5 cells >= 20%, or >= 30% top everywhere): {dec["marker_position"]}')
P(f'  static-shot copies (top-1% N9 median >= 2x bottom half, or same-spot >= 3x all): {dec["static_copies"]}')
P(f'  early-only (top-1% share of score at age 1-2 s >= 0.8): {dec["early_only"]}')
P(f'  evidence (top-10% enrichment >= 1.5 finds, <= 1.1 does not): {dec["evidence"]}')
out = 'smoke_top_score_tokens.json' if MAXV else 'top_score_tokens.json'
json.dump(dict(rows=rows, allunit=allunit, everywhere=everywhere, decisions=dec), open(f'{D}/{out}', 'w'), default=float)
