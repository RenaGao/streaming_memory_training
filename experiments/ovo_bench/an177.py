"""Does the second read help the store of the method more than a Random store? Usage: python an177.py <m175 dir> <m177 dir>
Per read X in (raw, sub, sub_ts, other): gain = X - plain on each store, then gain(method) - gain(random), paired by question across the two runs.
Original option order and mean of 4 cyclic orders; 95% video-level bootstrap (10,000 draws, seed 0)."""
import sys, json, glob, numpy as np
DO, DR = sys.argv[1], sys.argv[2]; NB = 10000; rng = np.random.default_rng(0)
def load(D):
    Q, V = {}, {}
    for f in sorted(glob.glob(f'{D}/*.jsonl')):
        for l in open(f):
            r = json.loads(l)
            if r['kind'] == 'q': Q[r['id']] = r
            else: V[r['video']] = r
    return Q, V
QO, VO = load(DO); QR, VR = load(DR)
assert set(QO) == set(QR), ('question sets differ', len(set(QO) - set(QR)), len(set(QR) - set(QO)))   # fail loudly
ids = sorted(QO); FULLSET = len(ids) == 1549
assert all(v.get('ret') == 'rand' for v in VR.values()), 'random folder is not a --ret rand run'
assert all(v.get('ret', 'score') == 'score' for v in VO.values()), 'ours folder is not a score run'
assert set(VO) == set(VR) and all(VO[v]['old_per_layer'] == VR[v]['old_per_layer'] and VO[v]['cr_scale'] == VR[v]['cr_scale'] for v in VO), 'store sizes differ'
for i in ids: assert QO[i]['gt'] == QR[i]['gt'] and QO[i]['video'] == QR[i]['video']
vids = sorted({QO[i]['video'] for i in ids}); vi = np.array([vids.index(QO[i]['video']) for i in ids]); nv = len(vids); IDX = rng.integers(0, nv, size=(NB, nv))
print(f'# m177: ours {DO} ({len(QO)} q) vs random {DR} ({len(QR)} q); paired: {len(ids)} questions, {nv} videos')
print('full set (1,549 q):', FULLSET, '| same stored entries per layer and cr_scale on every video: True | first-video checks recorded:', sum(1 for v in VR.values() if v.get('smoke')))
READS = ['plain', 'raw', 'sub', 'sub_ts', 'other']
def acc(Q, name):
    o0 = np.array([float(int(np.argmax(Q[i]['lg'][f'{name}@o0'])) == Q[i]['gt']) for i in ids])
    m4 = np.array([np.mean([float(int(np.argmax(Q[i]['lg'][f'{name}@o{k}'])) == (Q[i]['gt'] - k) % len(Q[i]['lg'][f'{name}@o0'])) for k in range(4)]) for i in ids])
    return o0, m4
A = {(s, n): acc(Q, n) for s, Q in (('ours', QO), ('random', QR)) for n in READS}
def ci(x):
    s = np.bincount(vi, weights=x, minlength=nv); c = np.bincount(vi, minlength=nv).astype(float); b = s[IDX].sum(1) / c[IDX].sum(1)
    return 100 * x.mean(), 100 * np.percentile(b, 2.5), 100 * np.percentile(b, 97.5)
f = lambda t: '%+.1f [%+.1f, %+.1f]' % t
print('\n| read | ours, original | ours, mean of 4 | random, original | random, mean of 4 |\n|---|---|---|---|---|')
for n in READS: print(f"| {n} | {100 * A[('ours', n)][0].mean():.1f} | {100 * A[('ours', n)][1].mean():.1f} | {100 * A[('random', n)][0].mean():.1f} | {100 * A[('random', n)][1].mean():.1f} |")
print(f"\nstore lead, plain read (ours - random; two runs): original {f(ci(A[('ours','plain')][0] - A[('random','plain')][0]))}, mean of 4 {f(ci(A[('ours','plain')][1] - A[('random','plain')][1]))}")
print('\n| read X | gain X - plain on ours, mean of 4 | gain on random, mean of 4 | flips +/- on random (orig) | gain(ours) - gain(random), original | gain(ours) - gain(random), mean of 4 |\n|---|---|---|---|---|---|')
R = {}
for n in READS[1:]:
    go = [A[('ours', n)][k] - A[('ours', 'plain')][k] for k in (0, 1)]; gr = [A[('random', n)][k] - A[('random', 'plain')][k] for k in (0, 1)]
    up = int(((A[('random', n)][0] == 1) & (A[('random', 'plain')][0] == 0)).sum()); dn = int(((A[('random', n)][0] == 0) & (A[('random', 'plain')][0] == 1)).sum())
    R[n] = dict(gr4=ci(gr[1]), dd0=ci(go[0] - gr[0]), dd4=ci(go[1] - gr[1]))
    print(f"| {n} | {f(ci(go[1]))} | {f(R[n]['gr4'])} | {up} / {dn} | {f(R[n]['dd0'])} | {f(R[n]['dd4'])} |")
g1 = R['raw']['gr4'][1] > 0; g2 = R['raw']['dd4'][1] > 0
print(f"\nRules: G1 read helps the Random store (raw - plain on random, mean of 4, CI above 0): {g1}; G2 gain larger on ours (CI above 0): {g2}")
print('Verdict:', 'helps any store, more on ours (gain difference above 0)' if (g1 and g2) else 'tied to the First-Impression store (no clear gain on Random)' if g2 else 'generic read any baseline can copy (not a method contribution)' if g1 else 'not measurable on the Random store')
print('(rules use the raw read: the subtraction adds nothing in m175.py, so raw is the read the paper would add; the sub row is printed for reference)')
gpu = sum(v.get('total', 0) for v in VR.values()) / 3600; print(f'random run GPU time (sum of per-video totals): {gpu:.2f} h; jobs {sorted({v.get("job") for v in VR.values()})}')
