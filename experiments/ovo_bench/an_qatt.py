"""T011 step 1 analysis (CPU): how much of the memory does a question use? Reads <video>.qatt.npz (m162, base stream, original option
order) with <video>.jsonl and <video>.store.npz from the same run. Everything is measured over what is in memory at question time
(prompt prefix + store + recent window); the full history is never needed. For each question and full-attention layer:
  share on video  = attention on stored + recent entries / total (rest: prompt prefix, question tokens)
  k(delta)        = fewest seconds of memory whose attention covers 1 - delta of the attention on video entries (Rena's coverage
                    bound, applied to the memory that survived); also as a share of the seconds in memory and of the entries in memory
  evidence share  = attention on the evidence seconds / attention on video entries; control: the same for a random span of the same
                    length in the same video (20 draws); ratio > 1 = the question looks at its evidence above chance
  top-k hits evidence = at least one evidence second among the k(0.1) seconds
Layers: per layer, and 'store' = sum over layers with stored entries. Split by correct / wrong answer (original order).
Usage: python an_qatt.py RESULTS_DIR [lvb_full_stream.jsonl] [stream]"""
import sys, os, json, glob
import numpy as np
D = sys.argv[1]
QF = sys.argv[2] if len(sys.argv) > 2 else '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/data/lvb_full_stream.jsonl'
SN = sys.argv[3] if len(sys.argv) > 3 else 'base'
QALL = {x['id']: x for x in map(json.loads, open(QF))}
rng = np.random.default_rng(11); DELTAS = (0.5, 0.2, 0.1)
FULL = None

def kcover(m, d):
    s = np.sort(m[m > 0])[::-1]
    if s.size == 0: return 0
    return int(np.searchsorted(np.cumsum(s), (1 - d) * s.sum() - 1e-12) + 1)

R = []
for fq in sorted(glob.glob(f'{D}/*.qatt.npz')):
    v = os.path.basename(fq)[:-len('.qatt.npz')]; Z = np.load(fq); ST = np.load(f'{D}/{v}.store.npz')
    rows = {r['id']: r for r in map(json.loads, open(f'{D}/{v}.jsonl')) if r['kind'] == 'q'}
    lays = sorted(int(k.split('__L')[1]) for k in ST.files if k.startswith(f'{SN}__L')); FULL = FULL or lays
    nC = None; ent = {}
    for li in lays:   # entries in memory per second (sum over KV heads), recent window counted per head
        A = ST[f'{SN}__L{li}']; rec = ST[f'{SN}__rec']; nh = max(A.shape[0], 1)
        nC_ = int(max(A.max() if A.size else 0, rec.max())) + 1; nC = max(nC or 0, nC_)
        ent[li] = (np.bincount(A[A >= 0].ravel(), minlength=nC_) if A.size else np.zeros(nC_)) + nh * np.bincount(rec, minlength=nC_)
    store_l = [li for li in lays if ST[f'{SN}__L{li}'].size > 0]
    for key in Z.files:
        if not key.startswith(f'{SN}__') or not key.endswith('__sec'): continue
        q = int(key.split('__')[1]); sec = Z[key]; tot = Z[f'{SN}__{q}__tot']; r = rows[q]; x = QALL[q]; nC = sec.shape[1]
        ok = int(np.argmax(r['lg'][f'{SN}@o0']) == r['gt'])
        ev = None
        if x.get('ev_a') is not None and x.get('ev_b') is not None:
            c = np.arange(nC); ev = c[(c < float(x['ev_b'])) & (c + 1 > float(x['ev_a']))]
            if ev.size == 0: ev = np.array([int(np.clip(round((float(x['ev_a']) + float(x['ev_b'])) / 2 - 0.5), 0, nC - 1))])
        views = {f'L{li}': (sec[j], tot[j], ent[li]) for j, li in enumerate(lays)}
        views['store'] = (sum(sec[lays.index(li)] for li in store_l), sum(tot[lays.index(li)] for li in store_l), sum(ent[li] for li in store_l))
        for name, (m, t, e) in views.items():
            e = np.pad(e, (0, max(0, nC - len(e))))[:nC]; vm = m.sum(); row = dict(video=v, q=q, view=name, ok=ok, share_video=float(vm / t[2]) if t[2] > 0 else np.nan,
                       share_prefix=float(t[0] / t[2]) if t[2] > 0 else np.nan, n_mem_sec=int((e > 0).sum()))
            for d in DELTAS:
                k = kcover(m, d); top = np.argsort(-m)[:k]
                row[f'k{d}'] = k; row[f'k{d}_secshare'] = k / max(row['n_mem_sec'], 1); row[f'k{d}_entshare'] = float(e[top].sum() / max(e.sum(), 1))
            if ev is not None and vm > 0:
                n = len(ev); row['ev_share'] = float(m[ev].sum() / vm)
                st_ = rng.integers(0, max(1, nC - n + 1), 20); row['rnd_share'] = float(np.mean([m[s:s + n].sum() / vm for s in st_]))
                row['top_hits_ev'] = int(np.isin(np.argsort(-m)[:row['k0.1']], ev).any())
            R.append(row)
assert R, f'no {SN}__*__sec in {D}/*.qatt.npz'
P = print
def med(rs, k): x = [r[k] for r in rs if k in r and r[k] == r[k]]; return float(np.median(x)) if x else float('nan')
def mean(rs, k): x = [r[k] for r in rs if k in r and r[k] == r[k]]; return float(np.mean(x)) if x else float('nan')
P(f'{D}: stream {SN}, {len({r["q"] for r in R})} questions, {len({r["video"] for r in R})} videos (medians over questions)\n')
P('| layer | share on video | on prompt prefix | seconds in memory | k(0.5) | k(0.2) | k(0.1) | k(0.1) / seconds | k(0.1) / entries | evidence share | random span | ratio | top-k(0.1) hits evidence |')
P('|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|')
for name in ['store'] + [f'L{li}' for li in FULL]:
    rs = [r for r in R if r['view'] == name]
    P(f"| {name} | {med(rs, 'share_video'):.3f} | {med(rs, 'share_prefix'):.3f} | {med(rs, 'n_mem_sec'):.0f} | {med(rs, 'k0.5'):.0f} | {med(rs, 'k0.2'):.0f} | {med(rs, 'k0.1'):.0f} | "
      f"{med(rs, 'k0.1_secshare'):.3f} | {med(rs, 'k0.1_entshare'):.3f} | {mean(rs, 'ev_share'):.3f} | {mean(rs, 'rnd_share'):.3f} | {mean(rs, 'ev_share') / max(mean(rs, 'rnd_share'), 1e-12):.2f} | {mean(rs, 'top_hits_ev'):.3f} |")
P('\nStore layers, by answer (original order):')
for ok in (1, 0):
    rs = [r for r in R if r['view'] == 'store' and r['ok'] == ok]
    P(f"  {'correct' if ok else 'wrong  '}: n {len(rs)}, k(0.1) / entries {med(rs, 'k0.1_entshare'):.3f}, evidence share {mean(rs, 'ev_share'):.3f} vs random {mean(rs, 'rnd_share'):.3f}, top-k hits evidence {mean(rs, 'top_hits_ev'):.3f}")
rs = [r for r in R if r['view'] == 'store']; c = med(rs, 'k0.1_entshare')
P(f"\nRULE for step 2 (fixed 2026-12-05): if k(0.1) covers <= 25% of the entries in memory (median, store layers), questions concentrate on a few "
  f"windows -> a read-only-these-windows method is worth a test; now {c:.3f} -> {'test step 2' if c <= 0.25 else 'do not build step 2'}")
json.dump(R, open(os.path.join(D, f'qatt_{SN}_summary.json'), 'w'), default=float)
