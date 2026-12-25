"""ovo-181 analysis (CPU, numpy only): Full KV on Qwen3.5-9B, Video-MME (results/r181/vmme) next to the bounded rows of ovo-171 phase B (results/r171/vmme_b), joined by question id.
Scoring and bootstrap as an_main_rows.py: orig = original option order (main score); mean4 = mean accuracy over the 4 cyclic orders; ordavg = option scores averaged over the orders
before the argmax (analysis only). Differences: paired by question across the two jobs, 95% CI from a video-level bootstrap (10,000 draws, seed 0); flips in the original order."""
import json, glob, os, collections, numpy as np
B = os.path.dirname(os.path.abspath(__file__))
def load(d):
    Q, V = {}, {}
    for f in sorted(glob.glob(f'{B}/results/{d}/*.jsonl')):
        for l in open(f):
            r = json.loads(l)
            if r['kind'] == 'q': assert r['id'] not in Q; Q[r['id']] = r
            else: V[r['video']] = r
    return Q, V
def score(q, nm):
    n = q['n']; L = [np.array(q['lg'][f'{nm}@o{o}'][:n]) for o in range(min(n, 4))]; c = [float(int(np.argmax(l)) == (q['gt'] - o) % n) for o, l in enumerate(L)]
    avg = np.mean([[l[(j - o) % n] for j in range(n)] for o, l in enumerate(L)], 0); return c[0], np.mean(c), float(int(np.argmax(avg)) == q['gt']), float(int(np.argmax(L[0])) == 0)
F, VF = load('r181/vmme'); O, VO = load('r171/vmme_b'); ids = sorted(O); assert set(F) == set(O) and all(F[i]['gt'] == O[i]['gt'] and F[i]['video'] == O[i]['video'] for i in ids)
Q = [O[i] for i in ids]; g = np.array([q['track'] for q in Q]); vid = [q['video'] for q in Q]
A = {'full': np.array([score(F[i], 'full') for i in ids]), 'Qf': np.array([score(F[i], 'Q') for i in ids]), **{k: np.array([score(O[i], k) for i in ids]) for k in ('base', 'Brand', 'Brec', 'Q')}}
print(f"# ovo-181: Full KV {len(VF)} videos / {len(F)} questions, joined with ovo-171 phase B ({len(O)} questions)")
ck = [v['smoke'] for v in VF.values() if v.get('smoke')]; print(f"first-video checks {len(ck)}, pass {sum(bool(c['pass']) for c in ck)}; videos with any eviction {sum(v['n_evict']['full'] != 0 for v in VF.values())}; peak {max(v['gb_peak'] for v in VF.values())} GB; per-video totals {sum(v['total'] for v in VF.values()) / 3600:.2f} GPU-h; GPUs {dict(collections.Counter(v['gpu'] for v in VF.values()))}")
same = np.mean([int(np.argmax(F[i]['lg']['Q@o0'][:F[i]['n']])) == int(np.argmax(O[i]['lg']['Q@o0'][:O[i]['n']])) for i in ids]); print(f"question only, same answer in the two jobs: {100 * same:.1f}% (right {int(A['Qf'][:, 0].sum())} / {int(A['Q'][:, 0].sum())})")
R = [('full', 'Full KV'), ('base', 'Later-Use Memory'), ('Brand', 'Random'), ('Brec', 'Recent'), ('Q', 'Question only')]; G = ['short', 'medium', 'long']
print('\n| read | right (orig) | orig | mean4 | ordavg | first% | short (orig) | medium (orig) | long (orig) |\n|---|---|---|---|---|---|---|---|---|')
for k, nm in R: a = A[k]; print(f'| {nm} | {int(a[:, 0].sum())} | ' + ' | '.join('%.1f' % (100 * a[:, i].mean()) for i in range(4)) + ' |' + ''.join(' %.1f |' % (100 * a[g == x, 0].mean()) for x in G))
def ci(x, m):
    v = [vid[i] for i in np.where(m)[0]]; u = sorted(set(v)); d = {y: j for j, y in enumerate(u)}; vi = np.array([d[y] for y in v]); W = np.random.default_rng(0).multinomial(len(u), np.ones(len(u)) / len(u), size=10000).astype(float)
    b = 100 * (W @ np.bincount(vi, weights=x[m], minlength=len(u))) / (W @ np.bincount(vi, minlength=len(u))); return '%+.1f [%+.1f, %+.1f]' % (100 * x[m].mean(), np.percentile(b, 2.5), np.percentile(b, 97.5))
al = np.ones(len(Q), bool); print('\n| difference | orig | flips + / - | mean4 | ordavg | medium (orig) | long (orig) |\n|---|---|---|---|---|---|---|')
for a, b, t in (('base', 'full', 'Later-Use - Full KV'), ('Brand', 'full', 'Random - Full KV'), ('Brec', 'full', 'Recent - Full KV')):
    d = A[a] - A[b]; print(f'| {t} | {ci(d[:, 0], al)} | {int((d[:, 0] > 0).sum())} / {int((d[:, 0] < 0).sum())} | {ci(d[:, 1], al)} | {ci(d[:, 2], al)} | {ci(d[:, 0], g == "medium")} | {ci(d[:, 0], g == "long")} |')
for i, t in ((0, 'orig'), (1, 'mean4')):
    for x, m in (('all', al), ('long', g == 'long')):
        f, l, r, c = (100 * A[k][m, i].mean() for k in ('full', 'base', 'Brand', 'Brec')); print(f'share of the Recent-to-Full-KV gap closed, {t}, {x}: Later-Use {100 * (l - c) / (f - c):.0f}%, Random {100 * (r - c) / (f - c):.0f}%')
