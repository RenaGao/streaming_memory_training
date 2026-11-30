"""ovo-157: same-budget subject bonus on top of Later-Use, full LVBench (103 videos, 1,549 q).

Four streams, one placement (m150 base / B1: m100lib.FACL, 8K per layer on average), no segment
section (nsec = 0). Only the retention score of entries leaving the recent window changes:

  base  = Later-Use (store), the paper score. Mode 'score': frozen later-use sum u_j, unchanged.
  Brand = Random. Mode 'rand': one uniform number per KV head when the entry leaves the window.
  Brec  = Recent. Mode 'recent': the token position (keeps the newest entries).
  Bsub  = Later-Use + subject bonus. Mode 'subject':

            s_j = u_j + alpha * mu_h * m_j

          m_j is 1 for a visual token of a main subject and 0 otherwise. mu_h is the mean of
          max(u, 0) on KV head h over the tokens leaving this step. alpha defaults to 0.5
          (--alpha). alpha 0 makes Bsub identical to base. Subjects are persistent compact
          regions of the chunk's own visual tokens (subject_score.SubjectTracker). The bonus
          is stacked on u_j; it does not replace it. Segment tokens are not used.

stream157 is m100lib.stream100 with two hooks (subject_score.patch_stream_source): an optional
per-chunk observe, and RETSC for the leaving-token score. Mode 'score' returns u_j and does not
observe, so base is the paper store.

Smoke (--smoke N): shortest video, N questions. On the first video of the process:
  stream157(mode=score) == stream100 bitwise (keys and values, every full-attention layer)
  stream157(mode=subject, alpha=0, observe on) == stream100 bitwise
  base / Brand / Brec / Bsub keep the same number of stored entries per layer (same budget).

    export SMT_ROOT=$PWD MEMC_MODEL=$PWD/models/Qwen3.5-2B
    export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
    cd experiments/ovo_bench
    python subject_score.py          # CPU case checks, no checkpoint and no dataset
    python m157.py --smoke 3         # shortest video, 3 questions, bitwise self-checks
    python m157.py --part 0 --nparts 1
    python an157.py                  # prints the table from results/r157/lvb
"""
import os, sys, json, time, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import subject_score as SUB
ap = argparse.ArgumentParser()
ap.add_argument('--part', type=int, default=0)
ap.add_argument('--nparts', type=int, default=1)
ap.add_argument('--outdir', default='results/r157/lvb')
ap.add_argument('--smoke', type=int, default=0)
ap.add_argument('--alpha', type=float, default=SUB.DEFAULT_ALPHA)
args = ap.parse_args()
if args.alpha < 0:
    raise SystemExit('alpha must be >= 0; alpha 0 keeps the paper later-use score')
sys.argv = [sys.argv[0]]
from m104lib import *
import m100lib, inspect
OD = f'{B}/{args.outdir}'; os.makedirs(OD, exist_ok=True)
GPU = torch.cuda.get_device_name(0); JOB = os.environ.get('SLURM_JOB_ID', ''); NODE = os.environ.get('SLURMD_NODENAME', '')
VALL = sorted({QALL[i]['video_rel'] for i in QALL}); SIDX = json.load(open(f'{B}/r47_seed_index.json'))
need = {v: max(nvis(QALL[i]['realtime']) for i in QALL if QALL[i]['video_rel'] == v) for v in VALL}
order = sorted(VALL, key=lambda v: (-need[v], v)); load_ = [0] * args.nparts; assign = [[] for _ in range(args.nparts)]
for v in order:
    j = int(np.argmin(load_)); assign[j].append(v); load_[j] += need[v]
vids = [sorted(VALL, key=lambda v: need[v])[0]] if args.smoke else assign[args.part]
qof = lambda v: sorted(i for i in QALL if QALL[i]['video_rel'] == v)
FBASE = list(m100lib.FACL)
_vcfg = getattr(model.config, 'vision_config', None)
MERGE = int(getattr(_vcfg, 'spatial_merge_size', 2) if _vcfg is not None else 2)
VARS = [('base', 'score'), ('Brand', 'rand'), ('Brec', 'recent'), ('Bsub', 'subject')]
_src = SUB.patch_stream_source(inspect.getsource(m100lib.stream100))
m100lib.RETS = SUB.RETS; m100lib.RETSC = SUB.RETSC
exec(_src, m100lib.__dict__); stream157 = m100lib.stream157
assert SUB.RETS['mode'] == 'score'
def rd(cache, mp, sid): return [round(float(a), 4) for a in qpass(cache, mp, sid, None, None, lens=False, scorer=lscore)[0]]
def rot(x, k): return dict(x, options=x['options'][k:] + x['options'][:k], gt=(x['gt'] - k) % 4)
def _eq(a, b):
    return bool(all(torch.equal(a.layers[li].keys, b.layers[li].keys) and torch.equal(a.layers[li].values, b.layers[li].values) for li in FULL))
FIRST = [True]
def one(v):
    t0 = time.time(); V = Vid(v, all_frames=True); assert V.nC == need[v]; Bc = build_inp(V.arr, list(range(V.nC)), V.nC); V.arr = None
    S = build_gpu(Bc); S['ks'] = Bc['ks']; nC = len(S['spans']); P = S['P']; mp = maxpos(S, nC - 1); tim = {'prep': 0.0}; VCc = vision_all(S); tim['prep'] = round(time.time() - t0, 1)
    qs = qof(v)[:args.smoke] if args.smoke else qof(v); LG = {i: {} for i in qs}; SM = {'segments': 0, 'alpha': args.alpha}; LAY = {}; OVR = {}
    SID = {(i, k): suffix(rot(QALL[i], k), post_q) for i in qs for k in range(4)}
    nsched = [min(MBUD, S['spans'][k_][1]) for k_ in range(nC)]; nsec = [0] * nC
    subj = None
    with torch.no_grad():
        for name, mode in VARS:
            SUB.RETS.update(mode=mode, alpha=args.alpha, tracker=None, observe=None, _lv=None, _m=None)
            tr = None
            if mode == 'subject':
                tr = SUB.SubjectTracker(); SUB.RETS['tracker'] = tr
                SUB.RETS['observe'] = SUB.make_observe(S['ids'], VCc, S['grid'], VTOK, tr, MERGE)
            t1 = time.time(); cache, lay, st = stream157(S, int(SIDX[v]), VCc, nsched, nsec, facl=FBASE)
            tim[f'stream_{name}'] = round(time.time() - t1, 1); LAY[name] = [d['old'] for d in lay]; OVR[name] = st['over_base_max']
            if name == 'Bsub':
                subj = tr.stats(); subj['alpha'] = args.alpha; subj['merge'] = MERGE
            if FIRST[0] and name == 'base':
                ref, _, _ = stream100(S, int(SIDX[v]), VCc, nsched, nsec, facl=FBASE)
                SM['score_eq_stream100'] = _eq(cache, ref); del ref; torch.cuda.empty_cache()
                SUB.RETS.update(mode='subject', alpha=0.0, _lv=None, _m=None)
                tr0 = SUB.SubjectTracker(); SUB.RETS['tracker'] = tr0
                SUB.RETS['observe'] = SUB.make_observe(S['ids'], VCc, S['grid'], VTOK, tr0, MERGE)
                c0, _, st0 = stream157(S, int(SIDX[v]), VCc, nsched, nsec, facl=FBASE)
                # cache is the mode-score stream. It matches stream100 when the check above passed, so this is the alpha-0 bitwise check.
                SM['subject_alpha0_eq_stream100'] = _eq(c0, cache); SM['subject_alpha0_budget'] = st0['over_base_max']
                SM['alpha0_saw_tokens'] = tr0.stats()['n_assigned']
                SUB.RETS.update(mode='score', alpha=args.alpha, tracker=None, observe=None, _lv=None, _m=None)
                del c0; torch.cuda.empty_cache()
            for i in qs:
                for k in range(4): LG[i][f'{name}@o{k}'] = rd(cache, mp, SID[(i, k)])
            del cache; torch.cuda.empty_cache()
        sizes = [LAY[n] for n, _ in VARS]
        SM['same_store_size'] = bool(all(s == sizes[0] for s in sizes)); SM['over_base_max'] = OVR
        if FIRST[0]:
            SM['pass'] = bool(SM['score_eq_stream100'] and SM['subject_alpha0_eq_stream100'] and SM['same_store_size'] and all(x <= 0 for x in OVR.values()))
            print('CHECK', json.dumps(SM), flush=True); FIRST[0] = False
    rows = [dict(kind='q', id=i, video=v, task=QALL[i]['task'], gt=QALL[i]['gt'], nC=nC, lg=LG[i]) for i in qs]
    vrow = dict(kind='video', video=v, nC=nC, P=P, mp=mp, sec=tim, old_per_layer=LAY, subject=subj, smoke=SM, gb_peak=round(torch.cuda.max_memory_allocated() / 1e9, 1), gpu=GPU, job=JOB, node=NODE, total=round(time.time() - t0, 1))
    with open(f'{OD}/{v}.jsonl.tmp', 'w') as fo:
        for r_ in rows + [vrow]: fo.write(json.dumps(r_) + '\n')
    os.replace(f'{OD}/{v}.jsonl.tmp', f'{OD}/{v}.jsonl')
    print(v, 'chunks', nC, 'q', len(qs), 'sec', tim, 'total', round(time.time() - t0, 1), 'right_o0', {n: sum(int(np.argmax(r['lg'][n + '@o0'])) == r['gt'] for r in rows) for n, _ in VARS}, 'subject', subj, flush=True)
    del S; torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
print('videos', vids, 'alpha', args.alpha, 'merge', MERGE, flush=True)
for v in vids:
    if not os.path.exists(f'{OD}/{v}.jsonl'): one(v)
print('ALL_DONE157', flush=True); sys.stdout.flush(); os._exit(0)
