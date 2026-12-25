"""ovo-173 analysis (2026-12-25): salience-weighted votes on Qwen3.5-9B, full LVBench (rules: tasks/T018_salience_votes_9b_accuracy.md §0).
Streams per video, all in one job: base (today's score), sal, shuf (content control for sal), top (top-25% voters), rand25 (control for
top), Q (question only). Paired differences with a video-level bootstrap (2,000 draws, seed 173); original option order decides (T018 §0),
mean of the 4 cyclic orders secondary. Secondary: longer half of the videos, per question type.
Videos come from two clusters (Spartan and the GPU handoff); each video's 5 streams ran in one job, so every pair is within one run.
If a second folder is given, the videos run on both are compared (same answers, and the paired differences on those videos per copy).
Usage: python3 an173.py [results/r173/lvb] [results/r173_handoff/handoff_results/job2/r173/lvb]"""
import json, glob, os, sys, collections, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
D = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, 'results/r173/lvb')
D2 = sys.argv[2] if len(sys.argv) > 2 else None

def load(d):
    rows, vrows = [], []
    for f in sorted(glob.glob(os.path.join(d, '*.jsonl'))):
        for l in open(f):
            r = json.loads(l)
            if r.get('kind') == 'q': rows.append(r)
            elif r.get('kind') == 'video': vrows.append(r)
    return rows, vrows

rows, vrows = load(D)
vids = sorted({r['video'] for r in rows}); vix = {v: i for i, v in enumerate(vids)}
print('questions', len(rows), 'videos', len(vids), 'video rows', len(vrows), '| expected 1549 / 103')
print('GPU types (videos):', dict(collections.Counter(r['gpu'] for r in vrows)))
spartan = {r['video'] for r in vrows if str(r.get('node', '')).startswith('spartan')}
print('videos run on Spartan:', len(spartan), '| on the handoff cluster:', len(vids) - len(spartan))
print('mode:', dict(collections.Counter(r.get('mode') for r in vrows)), '| WCAP', {r.get('WCAP') for r in vrows}, '| TOPF', {r.get('TOPF') for r in vrows})
sm = [r.get('smoke', {}) for r in vrows]
print('per-video checks: max |weight mean - 1|', max(s.get('weight_mean_dev', 0) for s in sm), '| max over_base', max(s.get('over_base_max', 0) for s in sm),
      '| videos missing checks', sum(1 for s in sm if 'weight_mean_dev' not in s))
eq = all(len({tuple(x) for x in r['old_per_layer'].values()}) == 1 for r in vrows)
print('same number of stored entries per layer in all 5 streams, every video:', eq)
print('GPU-hours (sum of per-video totals):', round(sum(r['total'] for r in vrows) / 3600, 2), '| peak GB', max(r['gb_peak'] for r in vrows))

def corr(r, n, k): return int(int(np.argmax(r['lg'][f'{n}@o{k}'])) == (int(r['gt']) - k) % 4)
names = ['base', 'sal', 'shuf', 'top', 'rand25', 'Q']
rng = np.random.default_rng(173); B = [rng.integers(0, len(vids), len(vids)) for _ in range(2000)]
v = np.array([vix[r['video']] for r in rows])

def boot(d, vv=v, nvid=len(vids), BB=B):
    sv = np.bincount(vv, weights=d, minlength=nvid); nv = np.bincount(vv, minlength=nvid)
    bs = [sv[b].sum() / max(nv[b].sum(), 1) * 100 for b in BB]
    return f"{d.mean()*100:+.2f} [{np.percentile(bs, 2.5):+.2f}, {np.percentile(bs, 97.5):+.2f}]", np.percentile(bs, 2.5), np.percentile(bs, 97.5)

def table(rows):
    return {n: (np.array([corr(r, n, 0) for r in rows]), np.array([np.mean([corr(r, n, k) for k in range(4)]) for r in rows])) for n in names}

out = table(rows)
print('\n| stream | correct (orig.) | orig. % | mean of 4 orders % |')
print('|---|---|---|---|')
for n in names:
    print(f"| {n} | {int(out[n][0].sum())} | {out[n][0].mean()*100:.2f} | {out[n][1].mean()*100:.2f} |")

pairs = [('sal', 'base'), ('sal', 'shuf'), ('shuf', 'base'), ('top', 'base'), ('top', 'rand25'), ('rand25', 'base'), ('base', 'Q')]
print('\n| comparison | orig. order [95% CI] | flips + / - (orig.) | mean of 4 orders [95% CI] |')
print('|---|---|---|---|')
ci = {}
for a, b in pairs:
    d0 = out[a][0] - out[b][0]; da = out[a][1] - out[b][1]
    s0, lo, hi = boot(d0); ci[(a, b)] = (lo, hi)
    print(f"| {a} - {b} | {s0} | +{int((d0 > 0).sum())} / -{int((d0 < 0).sum())} | {boot(da)[0]} |")

def verdict(x, ctl):
    lo, hi = ci[(x, 'base')]; lo2, hi2 = ci[(x, ctl)]
    if lo > 0 and lo2 > 0: return 'helps, and it is content (method change to propose to both humans)'
    if lo > 0: return f'helps over today, but not over {ctl}: any re-weighting, not salience (no method change)'
    if hi < 0: return 'below today: close the vote-weighting line (closed.md)'
    return 'not measurable at this size (report count and CI; no method change)'
print('\nT018 §0 outcome (original order):')
print('  sal:', verdict('sal', 'shuf'))
print('  top:', verdict('top', 'rand25'))

nC = {r['video']: int(r['nC']) for r in vrows}
med = float(np.median([nC[x] for x in vids]))
long_ = np.array([nC[r['video']] > med for r in rows])
print(f'\nlonger half of the videos (> {med:.0f} chunks = {med/60:.1f} min; {int(long_.sum())} q) vs shorter half ({int((~long_).sum())} q), orig. order | 4-order mean:')
for a, b in pairs[:6]:
    cells = []
    for m in (long_, ~long_):
        vv = v[m]
        cells.append(f"{boot((out[a][0]-out[b][0])[m], vv)[0]} | {boot((out[a][1]-out[b][1])[m], vv)[0]}")
    print(f"| {a} - {b} | longer: {cells[0]} | shorter: {cells[1]} |")

task = np.array([r['task'] for r in rows])
print('\nper question type, stream - base, orig. order [95% CI] (questions):')
for t in sorted(set(task.tolist())):
    m = task == t
    cells = [boot((out[a][0] - out['base'][0])[m], v[m])[0] for a in ('sal', 'shuf', 'top', 'rand25')]
    print(f"| {t} ({int(m.sum())}) | base {out['base'][0][m].mean()*100:.1f} % | sal {cells[0]} | shuf {cells[1]} | top {cells[2]} | rand25 {cells[3]} |")

if D2:
    rows2, vrows2 = load(D2)
    both = sorted({r['video'] for r in rows2} & spartan)   # copy 1 from Spartan, copy 2 from the handoff cluster
    print(f'\nvideos run on both clusters: {len(both)} (copy 1 = Spartan, in {D}; copy 2 = handoff cluster, in {D2})')
    by1 = {r['id']: r for r in rows if r['video'] in both}; by2 = {r['id']: r for r in rows2 if r['video'] in both}
    ids = sorted(set(by1) & set(by2))
    for n in names:
        same = np.mean([int(np.argmax(by1[i]['lg'][f'{n}@o{k}'])) == int(np.argmax(by2[i]['lg'][f'{n}@o{k}'])) for i in ids for k in range(4)])
        print(f"  {n}: same answer in {same*100:.1f} % of {len(ids)*4} reads")
    r1 = [by1[i] for i in ids]; r2 = [by2[i] for i in ids]
    t1, t2 = table(r1), table(r2)
    bix = {x: j for j, x in enumerate(both)}; vb = np.array([bix[r['video']] for r in r1])
    rb = np.random.default_rng(173); BB = [rb.integers(0, len(both), len(both)) for _ in range(2000)]
    print(f'  on these {len(ids)} questions, orig. order [95% CI]: copy 1 | copy 2')
    for a, b in pairs[:6]:
        print(f"  | {a} - {b} | {boot(t1[a][0]-t1[b][0], vb, len(both), BB)[0]} | {boot(t2[a][0]-t2[b][0], vb, len(both), BB)[0]} |")
