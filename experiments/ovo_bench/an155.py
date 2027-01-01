"""Table for m155.py -> results/r155/an155_out.md. Format as an150.py."""
import os, json, glob, collections, numpy as np
B = os.environ.get('SMT_ROOT', os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))) + '/experiments/ovo_bench'; R = f'{B}/results/r155'; OUT = []; P = lambda *a: OUT.append(' '.join(str(x) for x in a))
Q = {}; V = {}
for f in glob.glob(f'{R}/lvb/*.jsonl'):
    for l in open(f):
        x = json.loads(l)
        if x.get('kind') == 'q': Q[x['id']] = x
        elif x.get('kind') == 'video': V[x['video']] = x
ids = sorted(Q); vid = [Q[i]['video'] for i in ids]; am = lambda v: int(np.argmax(v))
def ok(i, k, o): v = Q[i]['lg'][f'{k}@o{o}']; return int(am(v) == (Q[i]['gt'] - o) % len(v))
def vec(k, OR): return np.array([np.mean([ok(i, k, o) for o in OR]) for i in ids])
def boot(d, n=10000):
    u = sorted(set(vid)); ix = {w: [j for j, z in enumerate(vid) if z == w] for w in u}; S = np.array([d[ix[w]].sum() for w in u]); r = np.random.default_rng(0)
    b = S[r.integers(0, len(u), (n, len(u)))].sum(1); return float(d.sum()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))
fm = lambda t: f'{t[0]:+.1f} [{t[1]:+.1f}, {t[2]:+.1f}]'
ROWS = [('base', 'base: the method'), ('Aage', 'Running sum / age'), ('Adecay', 'Running sum, half-life 300 s'), ('Ashared', 'One selection per layer'), ('A1', 'A1: store in all 6 layers'), ('A1mF', 'A1, early store hidden'), ('A1mB', 'A1, late store hidden'), ('Q', 'Question only')]
PAIRS = [('A1mF', 'A1'), ('A1mB', 'A1'), ('A1mF', 'A1mB')]
P('# m155 summary (an155.py output)\n'); P(f'Questions {len(ids)} / 1549; videos {len(V)} / 103; GPU: ' + ', '.join(f'{g} {n}' for g, n in collections.Counter(x['gpu'].replace('NVIDIA ', '') for x in V.values()).items()) + '\n')
for nm, OR in (('Original option order (main)', [0]), ('Mean over 4 option orders', [0, 1, 2, 3])):
    b0 = vec('base', OR); P(f'## {nm}\n'); P('| Row | Correct | Accuracy | Difference to base [95% CI] |' + (' First shown option |' if OR == [0] else '')); P('|---|---|---|---|' + ('---|' if OR == [0] else ''))
    for k, lab in ROWS:
        x = vec(k, OR); d = '–' if k == 'base' else fm(boot(x - b0)); fo = f' {sum(am(Q[i]["lg"][k + "@o0"]) == 0 for i in ids)} |' if OR == [0] else ''
        P(f'| {lab} | {x.sum():.1f} | {100 * x.sum() / len(ids):.2f}% | {d} |' + fo)
    for a_, b_ in PAIRS: P(f'- {a_} − {b_}: {fm(boot(vec(a_, OR) - vec(b_, OR)))}')
    P('')
T = collections.defaultdict(list)
for j, i in enumerate(ids): T[Q[i]['task']].append(j)
P('## By question type (correct, original order)\n'); P('| Type | Questions | ' + ' | '.join(k for k, _ in ROWS) + ' |'); P('|---|---|' + '---|' * len(ROWS))
M = {k: vec(k, [0]) for k, _ in ROWS}
for t in sorted(T, key=lambda t: -len(T[t])): P(f'| {t} | {len(T[t])} | ' + ' | '.join(str(int(M[k][T[t]].sum())) for k, _ in ROWS) + ' |')
P('\nSeparate run (m115a.py): Full KV 583, the method 686.')
sm = [x['smoke'] for x in V.values() if x.get('smoke')]; P(f'Checks (first video): {json.dumps(sm[:1], ensure_ascii=False)}')
P(f'Stored entries per layer (median video): ' + json.dumps({k: sorted((x["old_per_layer"][k] for x in V.values()), key=sum)[len(V) // 2] for k in ("base", "Aage", "Adecay", "Ashared", "A1")}))
P(f'Sum of per-video times {sum(x["total"] for x in V.values()) / 3600:.2f} h')
open(f'{R}/an155_out.md', 'w').write('\n'.join(OUT) + '\n'); print('\n'.join(OUT))
