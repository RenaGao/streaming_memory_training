"""OVO-Bench table, Qwen3.5-2B -> results/r154/an154g_out.md. Merges m152.py (Full KV, the method) with m154g.py (Recent, Random), same videos and
questions. Original option order; paired, video-clustered bootstrap (10,000 draws, seed 0). Official-style score = per-track mean of task accuracies,
then the mean of the tracks."""
import os, json, glob, collections, numpy as np
B = os.environ.get('SMT_ROOT', os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))) + '/experiments/ovo_bench'; OUT = []; P = lambda *a: OUT.append(' '.join(str(x) for x in a))
Q = {}
for e, sub in (('152', 'ovo'), ('154', 'ovo')):
    for f in glob.glob(f'{B}/results/r{e}/{sub}/*.jsonl'):
        for l in open(f):
            x = json.loads(l)
            if x.get('kind') != 'q': continue
            if x['id'] in Q: assert Q[x['id']]['gt'] == x['gt'] and Q[x['id']]['video'] == x['video']; Q[x['id']]['lg'].update(x['lg'])
            else: Q[x['id']] = x
NG = 0
for f in glob.glob(f'{B}/results/r154/ovo_g/*.jsonl'):   # rerun on the matching GPU type overrides the first run
    for l in open(f):
        x = json.loads(l)
        if x.get('kind') == 'q': Q[x['id']]['lg'].update(x['lg']); NG += 1
ids = sorted(Q); vid = [Q[i]['video'] for i in ids]
P_ = None
ROWS = [('full', 'Full KV (no limit, reference)'), ('Brec', 'Recent'), ('Brand', 'Random'), ('b1', 'The method')]
miss = [i for i in ids if not all(f'{k}@o0' in Q[i]['lg'] for k, _ in ROWS)]; assert not miss, len(miss)
ok = lambda i, k: int(np.argmax(Q[i]['lg'][f'{k}@o0'][:Q[i]['n_opt']]) == Q[i]['gt'])
M = {k: np.array([ok(i, k) for i in ids]) for k, _ in ROWS}
def boot(d, n=10000):
    u = sorted(set(vid)); ix = collections.defaultdict(list)
    for j, w in enumerate(vid): ix[w].append(j)
    S = np.array([d[ix[w]].sum() for w in u]); b = S[np.random.default_rng(0).integers(0, len(u), (n, len(u)))].sum(1)
    return f'{d.sum():+d} [{np.percentile(b, 2.5):+.0f}, {np.percentile(b, 97.5):+.0f}]'
trk = collections.defaultdict(lambda: collections.defaultdict(list))
for j, i in enumerate(ids): trk[Q[i]['track']][Q[i]['task']].append(j)
def off(k):
    r = {t: 100 * np.mean([M[k][jj].mean() for jj in trk[t].values()]) for t in trk}; return r, np.mean(list(r.values()))
P(f'# OVO-Bench backward + real-time, Qwen3.5-2B, M = 8,192\n'); P(f'Questions {len(ids)}; videos {len(set(vid))}; questions rerun on the matching GPU type {NG}\n')
P('| Row | Correct | Accuracy | Difference to the method [95% CI] | Real-time (official) | Backward (official) | Mean (official) |'); P('|---|---|---|---|---|---|---|')
for k, lab in ROWS:
    r, a = off(k); P(f'| {lab} | {M[k].sum()} | {100 * M[k].mean():.2f}% | {"–" if k == "b1" else boot(M[k] - M["b1"])} | {r["realtime"]:.2f} | {r["backward"]:.2f} | {a:.2f} |')
P('\n## By question type (correct)\n'); P('| Track | Type | Questions | ' + ' | '.join(l for _, l in ROWS) + ' |'); P('|---|---|---|' + '---|' * len(ROWS))
for t in trk:
    for task, jj in sorted(trk[t].items()): jj = np.array(jj); P(f'| {t} | {task} | {len(jj)} | ' + ' | '.join(str(M[k][jj].sum()) for k, _ in ROWS) + ' |')
open(f'{B}/results/r154/an154g_out.md', 'w').write('\n'.join(OUT) + '\n'); print('\n'.join(OUT))
