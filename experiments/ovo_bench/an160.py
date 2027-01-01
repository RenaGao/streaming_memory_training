"""DeltaS (Qwen3.5-2B) on Video-MME -> results/r160/an160_out.md, original option order; the other rows come from m153.py (same questions). Paired
differences against the method with a video-level bootstrap (10,000 draws, seed 0)."""
import os
import json, glob, numpy as np, collections
B_ = os.environ.get('SMT_ROOT', os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))) + '/experiments/ovo_bench'; OUT = []; P = lambda *a: OUT.append(' '.join(str(x) for x in a))
def load(d):
    Q = {}
    for f in glob.glob(d + '/*.jsonl'):
        for l in open(f):
            x = json.loads(l)
            if x.get('kind') == 'q': Q[x['id']] = x
    return Q
A = load(f'{B_}/results/r160/vmme'); Bq = load(f'{B_}/results/r153/vmme')
ids = sorted(i for i in Bq if i in A); vid = {i: Bq[i]['video'] for i in ids}
ok = lambda x, k: int(np.argmax(x['lg'][k + '@o0'][:x['n_opt']]) == x['gt'])
def boot(s, d, n=10000):
    u = sorted({vid[i] for i in s}); ix = {w: [j for j, i in enumerate(s) if vid[i] == w] for w in u}; S = np.array([d[ix[w]].sum() for w in u]); r = np.random.default_rng(0)
    b = S[r.integers(0, len(u), (n, len(u)))].sum(1); N = len(s); return f'{100 * d.sum() / N:+.1f} [{100 * np.percentile(b, 2.5) / N:+.1f}, {100 * np.percentile(b, 97.5) / N:+.1f}]'
P('# m160 summary (an160.py output)\n'); P(f'Questions {len(ids)} / 2700; videos {len(set(vid.values()))} / 900\n')
P('| Split | Questions | DeltaS | The method | Full KV | DeltaS − the method [95% CI] |'); P('|---|---|---|---|---|---|')
for tr in (None, 'long', 'medium', 'short'):
    s = [i for i in ids if tr is None or Bq[i]['track'] == tr]
    ds = np.array([ok(A[i], 'DS') for i in s]); st = np.array([ok(Bq[i], 'r0') for i in s])
    P(f"| {tr or 'all'} | {len(s)} | {100 * ds.mean():.1f} | {100 * st.mean():.1f} | {100 * np.mean([ok(Bq[i], 'full') for i in s]):.1f} | {boot(s, ds - st)} |")
P(f"\nFirst shown option (DeltaS): {sum(int(np.argmax(A[i]['lg']['DS@o0'][:A[i]['n_opt']]) == 0) for i in ids)} / {len(ids)}")
open(f'{B_}/results/r160/an160_out.md', 'w').write('\n'.join(OUT) + '\n'); print('\n'.join(OUT))

