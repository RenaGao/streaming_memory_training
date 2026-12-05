"""T010 analysis (CPU): is the evidence still in memory when the question is read? Works on any run that wrote <video>.store.npz
next to <video>.jsonl (m161 / m162 / m163 after 2026-12-05).
Evidence chunks of a question = 1-s chunks overlapping the LVBench evidence time [ev_a, ev_b] (none -> nearest chunk); questions
without evidence times are left out. Per stream and question:
  cov     = share of evidence chunks with at least one entry in memory, averaged over (store layer, KV head); a chunk still in the
            recent window counts as kept in every layer. Store layers = layers that hold stored entries in that stream.
  tok     = entries in memory per evidence second (mean over store layer, KV head); cov can saturate on long stores, tok does not
  cov_rnd, tok_rnd = the same two measures for a span of the same length at a random place in the video (20 draws, same seed for all streams):
            the control for "keeps this question's evidence" vs "keeps that much of the video anywhere"
Accuracy: original option order (o0) and mean over the 4 cyclic orders. Differences vs the first stream (base) with 95% video-level
bootstrap (10,000). Link to answers: per question, across streams, correlation of cov with 4-order accuracy; and accuracy change vs
base split by whether the stream kept more / the same / less evidence than base.
Usage: python an_evkept.py RESULTS_DIR [lvb_full_stream.jsonl]"""
import sys, os, json, glob
import numpy as np
D = sys.argv[1]
QF = sys.argv[2] if len(sys.argv) > 2 else '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/data/lvb_full_stream.jsonl'
QALL = {x['id']: x for x in map(json.loads, open(QF))}
rng = np.random.default_rng(10)

def ev_chunks(ea, eb, nC):
    c = np.arange(nC); hit = c[(c < eb) & (c + 1 > ea)]
    return hit if len(hit) else np.array([int(np.clip(round((ea + eb) / 2 - 0.5), 0, nC - 1))])

def coverage(Z, name, chunks, nC):
    """(cov, tok) for a set of chunks in stream `name`."""
    rec = set(Z[f'{name}__rec'].tolist()); inrec = np.array([c in rec for c in chunks])
    covs, toks = [], []
    for key in Z.files:
        if not key.startswith(f'{name}__L'): continue
        A = Z[key]
        if A.size == 0: continue
        for h in range(A.shape[0]):
            cnt = np.bincount(A[h][A[h] >= 0], minlength=nC)[chunks]
            covs.append(np.mean((cnt > 0) | inrec)); toks.append(cnt.sum() / len(chunks))
    if not covs: return float(np.mean(inrec)), 0.0
    return float(np.mean(covs)), float(np.mean(toks))

R = []   # one row per (question, stream)
for fj in sorted(glob.glob(f'{D}/*.jsonl')):
    v = os.path.basename(fj)[:-6]; fs = f'{D}/{v}.store.npz'
    if not os.path.exists(fs): continue
    Z = np.load(fs); rows = [json.loads(l) for l in open(fj)]; vrow = [r for r in rows if r['kind'] == 'video'][0]; nC = vrow['nC']
    names = sorted({k.split('__')[0] for k in Z.files}, key=lambda n: (n != 'base', n))
    for r in rows:
        if r['kind'] != 'q': continue
        x = QALL[r['id']]
        if x.get('ev_a') is None or x.get('ev_b') is None: continue
        E = ev_chunks(float(x['ev_a']), float(x['ev_b']), nC); n = len(E)
        starts = rng.integers(0, max(1, nC - n + 1), 20)
        for name in names:
            if f'{name}@o0' not in r['lg']: continue
            cov, tok = coverage(Z, name, E, nC)
            rr = np.array([coverage(Z, name, np.arange(s, min(s + n, nC)), nC) for s in starts]); cr, tr = float(rr[:, 0].mean()), float(rr[:, 1].mean())
            acc = [int(np.argmax(r['lg'][f'{name}@o{k}']) == (r['gt'] - k) % 4) for k in range(4)]
            R.append(dict(video=v, q=r['id'], stream=name, cov=cov, tok=tok, cov_rnd=cr, tok_rnd=tr, a0=acc[0], a4=float(np.mean(acc)), ev_sec=n))

assert R, f'no <video>.store.npz with matching jsonl in {D}'
streams = sorted({r['stream'] for r in R}, key=lambda n: (n != 'base', n)); ref = streams[0]
vids = sorted({r['video'] for r in R})
by = {(r['q'], r['stream']): r for r in R}
def per_video(stream, key):
    out = {}
    for r in R:
        if r['stream'] == stream: out.setdefault(r['video'], []).append(r[key])
    return out
def boot_diff(s, key, B_=10000):
    pv = {}
    for r in R:
        if r['stream'] == s and (r['q'], ref) in by: pv.setdefault(r['video'], []).append(r[key] - by[(r['q'], ref)][key])
    vs = sorted(pv); sums = np.array([np.sum(pv[v]) for v in vs]); cnt = np.array([len(pv[v]) for v in vs])
    idx = rng.integers(0, len(vs), (B_, len(vs))); bs = sums[idx].sum(1) / cnt[idx].sum(1)
    return sums.sum() / cnt.sum(), np.percentile(bs, 2.5), np.percentile(bs, 97.5)

P = print
nq = len({r['q'] for r in R}); P(f'{D}: {len(vids)} videos, {nq} questions with evidence times; reference stream = {ref}\n')
P('| stream | correct o0 | 4-order mean | evidence kept (cov) | random span kept | ratio | entries per evidence second | random span | ratio | cov − base [95% CI] | 4-order acc − base [95% CI] |')
P('|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|')
summ = {}
for s in streams:
    rs = [r for r in R if r['stream'] == s]; c = np.mean([r['cov'] for r in rs]); cr = np.mean([r['cov_rnd'] for r in rs])
    line = f"| {s} | {sum(r['a0'] for r in rs)} | {np.mean([r['a4'] for r in rs]) * 100:.1f}% | {c:.3f} | {cr:.3f} | {c / max(cr, 1e-9):.2f} | {np.mean([r['tok'] for r in rs]):.1f} | {np.mean([r['tok_rnd'] for r in rs]):.1f} | {np.mean([r['tok'] for r in rs]) / max(np.mean([r['tok_rnd'] for r in rs]), 1e-9):.2f} |"
    if s == ref: line += ' – | – |'
    else:
        d, lo, hi = boot_diff(s, 'cov'); da, la, ha = boot_diff(s, 'a4'); line += f' {d:+.3f} [{lo:+.3f}, {hi:+.3f}] | {da * 100:+.2f} [{la * 100:+.2f}, {ha * 100:+.2f}] |'
    P(line); summ[s] = dict(cov=c, cov_rnd=cr, n=len(rs))
P('\nLink to answers')
rhos = []
for q in sorted({r['q'] for r in R}):
    xs = [by[(q, s)] for s in streams if (q, s) in by]
    c = np.array([x['cov'] for x in xs]); a = np.array([x['a4'] for x in xs])
    if c.std() > 0 and a.std() > 0: rhos.append(np.corrcoef(c, a)[0, 1])
P(f'  per question, across streams: mean correlation of evidence kept with 4-order accuracy {np.mean(rhos):+.3f} over {len(rhos)} questions where both vary')
P('  accuracy change vs base (4-order, percentage points) by evidence kept relative to base:')
for s in streams[1:]:
    g = {'more': [], 'same': [], 'less': []}
    for q in {r['q'] for r in R if r['stream'] == s}:
        if (q, ref) not in by: continue
        dc = by[(q, s)]['cov'] - by[(q, ref)]['cov']; da = by[(q, s)]['a4'] - by[(q, ref)]['a4']
        g['more' if dc > 0.05 else 'less' if dc < -0.05 else 'same'].append(da)
    P(f"    {s:10s} " + '  '.join(f"{k}: n {len(x):4d} {np.mean(x) * 100 if x else float('nan'):+6.2f}" for k, x in g.items()))
# ---- T013 screening: does a small part of the video take over the store? (per stream, store layers, mean over KV heads)
P('\nT013 crowding: share of stored entries held by the busiest 10% of seconds in memory, and evidence kept by right vs wrong answers')
CR = {}
for fj in sorted(glob.glob(f'{D}/*.jsonl')):
    v = os.path.basename(fj)[:-6]; fs = f'{D}/{v}.store.npz'
    if not os.path.exists(fs): continue
    Z = np.load(fs)
    for key in Z.files:
        if '__L' not in key or Z[key].size == 0: continue
        s_ = key.split('__')[0]; A = Z[key]
        for h in range(A.shape[0]):
            c = np.bincount(A[h][A[h] >= 0]); c = np.sort(c[c > 0])[::-1]
            if c.size: CR.setdefault(s_, []).append(c[:max(1, int(np.ceil(0.1 * c.size)))].sum() / c.sum())
for s_ in streams:
    if s_ not in CR: continue
    rs = [r for r in R if r['stream'] == s_]; tr_ = [r['tok'] for r in rs if r['a4'] >= 0.5]; tw_ = [r['tok'] for r in rs if r['a4'] < 0.5]
    P(f"  {s_:10s} busiest 10% of seconds hold {np.median(CR[s_]):.3f} of the store; entries per evidence second: right {np.mean(tr_) if tr_ else float('nan'):.2f}, wrong {np.mean(tw_) if tw_ else float('nan'):.2f}")
if ref in CR:
    rs = [r for r in R if r['stream'] == ref]; tr_ = np.mean([r['tok'] for r in rs if r['a4'] >= 0.5] or [np.nan]); tw_ = np.mean([r['tok'] for r in rs if r['a4'] < 0.5] or [np.nan])
    go = np.median(CR[ref]) >= 0.40 and tw_ < tr_
    P(f"  RULE (fixed 2026-12-05, {ref}): busiest 10% hold >= 0.40 of the store and wrong answers keep fewer evidence entries than right ones -> "
      f"{'build the rarity bonus (T013 step 2)' if go else 'no crowding problem shown: do not build it'}")
json.dump(dict(rows=R, summary=summ), open(os.path.join(D, 'evkept_summary.json'), 'w'), default=float)
