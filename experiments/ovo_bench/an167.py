"""ovo-167 analysis (CPU): first-option preference by model (2B / 9B), stream (Q, base, Brand) and read (new = qpass bf16, f32 = same pass
float32 letters, old = model's own attention path). Per read: share of answers in the first displayed slot over all 4 cyclic orders (an
unbiased reader gives 25%), the same at the original order with the truth share, accuracy at the original order and order-averaged (letter
scores averaged over the 4 orders after rotating back), exact ties of the top score, median letter probability and the share of reads whose
top token is not a letter. Also: how often the new and old reads give the same answer on the same cache.
Usage: python an167.py [results/r167]"""
import sys, json, glob, os
import numpy as np
D = sys.argv[1] if len(sys.argv) > 1 else 'results/r167'
def load(m):
    R = []
    for f in sorted(glob.glob(f'{D}/{m}/*.jsonl')):
        for l in open(f):
            d = json.loads(l)
            if d['kind'] == 'q': R.append(d)
    return R
def back(sc, k):   # scores of rotated order k -> original option index
    s = np.empty(4); s[[(j + k) % 4 for j in range(4)]] = sc; return s
P = print
for m in ('2b', '9b'):
    R = load(m)
    if not R: P(f'{m}: no files'); continue
    vids = sorted({r['video'] for r in R}); P(f'\n== {m}: {len(R)} questions, {len(vids)} videos; truth in slot A at the original order {np.mean([r["gt"] == 0 for r in R]) * 100:.1f}%')
    P(f'  {"read":14s} {"A, 4 orders":>11s} {"A, orig":>8s} {"acc orig":>8s} {"acc avg":>8s} {"ties":>6s} {"letter p":>8s} {"top not letter":>14s}')
    for key in ('Q', 'base', 'base_f32', 'base_old', 'Brand', 'Brand_f32', 'Brand_old'):
        if f'{key}@o0' not in R[0]['lg']: continue
        a4 = np.mean([np.argmax(r['lg'][f'{key}@o{k}']) == 0 for r in R for k in range(4)])
        a0 = np.mean([np.argmax(r['lg'][f'{key}@o0']) == 0 for r in R])
        acc = np.mean([np.argmax(r['lg'][f'{key}@o0']) == r['gt'] for r in R])
        avg = np.mean([np.argmax(sum(back(np.array(r['lg'][f'{key}@o{k}']), k) for k in range(4))) == r['gt'] for r in R])
        tie = np.mean([sum(np.array(r['lg'][f'{key}@o{k}']) == max(r['lg'][f'{key}@o{k}'])) > 1 for r in R for k in range(4)])
        dk = key.replace('_f32', '') if not key.endswith('_old') else None
        if dk and f'{dk}@o0' in R[0].get('diag', {}):
            ms = np.median([r['diag'][f'{dk}@o{k}']['mass'] for r in R for k in range(4)])
            nl = np.mean([r['diag'][f'{dk}@o{k}']['top'].strip() not in 'ABCD' or r['diag'][f'{dk}@o{k}']['top'].strip() == '' for r in R for k in range(4)])
            extra = f'{ms:8.3f} {nl * 100:13.1f}%'
        else: extra = f'{"-":>8s} {"-":>14s}'
        P(f'  {key:14s} {a4 * 100:10.1f}% {a0 * 100:7.1f}% {acc * 100:8.1f} {avg * 100:8.1f} {tie * 100:5.1f}% {extra}')
    for s in ('base', 'Brand'):
        same = np.mean([np.argmax(r['lg'][f'{s}@o{k}']) == np.argmax(r['lg'][f'{s}_old@o{k}']) for r in R for k in range(4)])
        P(f'  {s}: new and old read give the same answer on {same * 100:.1f}% of reads')
    tops = {}
    for r in R:
        for k in range(4): t = repr(r['diag'][f'base@o{k}']['top']); tops[t] = tops.get(t, 0) + 1
    P('  base, most common top tokens: ' + ', '.join(f'{t} {n}' for t, n in sorted(tops.items(), key=lambda x: -x[1])[:6]))
    P('  by video length, base new read, share of answers in slot A over 4 orders:')
    for lo, hi in ((60, 90), (90, 120), (120, 10 ** 6)):
        sub = [r for r in R if lo * 60 <= r['realtime'] < hi * 60]
        if sub: P(f'    {lo}-{hi if hi < 10 ** 6 else "+"} min: {len(sub)} q, {np.mean([np.argmax(r["lg"][f"base@o{k}"]) == 0 for r in sub for k in range(4)]) * 100:.1f}%')
