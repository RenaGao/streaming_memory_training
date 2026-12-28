"""ovo-190 analysis (CPU, numpy only): PR 14's two-pass read on Gemma 4 E4B, full LVBench, two independent outside runs of gemma3r.py (GPU handoff Job 3).
Each run alone: an_gemma3r.py results/rg3_handoff/<runner>/lvb_full. This script checks both runs against the question file and averages them per question.
orig = original option order; mean4 = mean over the 4 cyclic orders; 95% CI: video-level bootstrap, 10,000 draws, seed 0."""
import json, glob, os, numpy as np
B = os.path.dirname(os.path.abspath(__file__)); U = ('CaC033', 'cklxx'); GT = {}
for l in open(f'{B}/data/lvb_full_stream.jsonl'): r = json.loads(l); GT[r['id']] = (r['gt'], r['video_rel'])
def load(d):
    Q, V = {}, {}
    for f in glob.glob(d + '/*.jsonl'):
        for l in open(f):
            r = json.loads(l)
            if r['kind'] == 'q': assert r['id'] not in Q; Q[r['id']] = r
            else: V[r['video']] = r
    return Q, V
R = {u: load(f'{B}/results/rg3_handoff/{u}/lvb_full') for u in U}; ids = sorted(GT)
for u, (Q, V) in R.items():
    ck = [v['checks'] for v in V.values() if v.get('checks')]
    print(f"{u}: {len(V)} videos / {len(Q)} questions; answers and videos match the question file {set(Q) == set(GT) and all((Q[i]['gt'], Q[i]['video']) == GT[i] for i in ids)}; first-video checks {len(ck)}, pass {sum(c['pass'] and c['read']['pass'] for c in ck)}; peak {max(v['gb_peak'] for v in V.values())} GB; per-video totals {sum(v['total'] for v in V.values()) / 3600:.2f} GPU-h; GPUs {sorted({v['gpu'] for v in V.values()})}")
vids = sorted({GT[i][1] for i in ids}); vi = np.array([vids.index(GT[i][1]) for i in ids]); W = np.random.default_rng(0).multinomial(len(vids), np.ones(len(vids)) / len(vids), size=10000).astype(float); den = W @ np.bincount(vi)
def acc(Q, k): return np.array([(lambda c: (c[0], np.mean(c)))([float(int(np.argmax(Q[i]['lg'][f'{k}@o{j}'])) == (Q[i]['gt'] - j) % Q[i]['n']) for j in range(min(Q[i]['n'], 4))]) for i in ids])
def ci(x): b = 100 * (W @ np.bincount(vi, weights=x)) / den; return '%+.1f [%+.1f, %+.1f]' % (100 * x.mean(), *np.percentile(b, [2.5, 97.5]))
ARMS = ('raw', 'raw_nogate', 'sub', 'sub_ts', 'other'); A = {(u, k): acc(R[u][0], k) for u in U for s in ('ours', 'rand') for k in [s] + [f'{s}.{a}' for a in ARMS]}
print('same answer in the two runs, plain read, original order: ' + ', '.join('%s %.1f%%' % (k, 100 * np.mean([int(np.argmax(R[U[0]][0][i]['lg'][k + '@o0'])) == int(np.argmax(R[U[1]][0][i]['lg'][k + '@o0'])) for i in ids])) for k in ('ours', 'rand')))
M = {k: (A[U[0], k] + A[U[1], k]) / 2 for u, k in A if u == U[0]}
print('\nMean of the two runs\n| read | ours, orig | ours, mean4 | random, orig | random, mean4 |\n|---|---|---|---|---|')
for a in ('',) + ARMS: k = lambda s: s + ('.' + a if a else ''); print(f'| {a or "plain"} | ' + ' | '.join('%.1f' % (100 * M[k(s)][:, j].mean()) for s in ('ours', 'rand') for j in (0, 1)) + ' |')
print('\n| read - plain, mean4 | ours, ' + ' | ours, '.join(U) + ' | ours, mean of runs | random, mean of runs | gain(ours) - gain(random) |\n|---|---|---|---|---|---|')
for a in ARMS:
    d = {s: (M[f'{s}.{a}'] - M[s])[:, 1] for s in ('ours', 'rand')}; print(f'| {a} | ' + ' | '.join(ci((A[u, f'ours.{a}'] - A[u, 'ours'])[:, 1]) for u in U) + f" | {ci(d['ours'])} | {ci(d['rand'])} | {ci(d['ours'] - d['rand'])} |")
print('\nplain read, ours - random (mean of runs): orig ' + ci((M['ours'] - M['rand'])[:, 0]) + ', mean4 ' + ci((M['ours'] - M['rand'])[:, 1]))
