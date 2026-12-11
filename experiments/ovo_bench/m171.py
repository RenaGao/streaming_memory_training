"""ovo-171 (2026-12-10, no training, no segments): Video-MME, all 900 videos / 2,700 MC (short / medium / long, no subtitles), Qwen3.5-9B,
M = 8,192, each question asked at its video end. 9B main-table rows for Video-MME (user 2026-12-10: run 9B Video-MME first; DeltaS and, if
time runs out, Recency / Random are cited from the DeltaS paper, whose main table is Qwen3.5-9B on the same benchmark).
Code = m165.py (ovo-165) with only: the data file (data/videomme/vmme_stream.jsonl), the default stream list, rows carry Video-MME fields
(track = short / medium / long, domain), the video row records MEMC_MODEL and the store layout, and a failed smoke check exits with code 3
so that runs queued with afterok on the smoke never start. MEMC_MODEL = Qwen3.5-9B is set in m171.slurm; the layout comes from the model
config as in ovo-161 (m161.py): store in full-attention layers 3/7/11/15 at 2x, 19/23/27/31 prompt prefix + recent window (1,024).
Two phases (user 2026-12-10: our row first): phase A = base only (+ question only) -> results/r171/vmme; phase B = base, Brand, Brec in one
job -> results/r171/vmme_b, so Later-Use minus Random / Recent stays paired within a job; phase A's base is the fallback row and a
cross-job check of phase B's base. Original m165 docstring follows."""
"""ovo-165 (2026-12-07, no training, no segments): LongVideoBench validation (Wu et al. 2024), all 1,337 MC on 753 videos, Qwen3.5-2B,
M = 8,192, vision only (no subtitles), each question asked at its video end (offline protocol). Main-table rows for a second long benchmark
(user 2026-12-07: report the full validation set, the 15-60 min group as a breakdown; T008 section 9).
Six reads per video, all streams in the same job so differences are paired:
  full   = full KV (all 6 full-attention layers keep everything; stream150 with facl 1 and an unbounded schedule, as ovo-153 'full')
  base   = Later-Use Memory = B1 (frozen later-use score, top-k per (layer, KV head), store in layers 3/7/11 at 2x)     [ovo-150 base]
  Brand  = base layout, uniform random retention score                                                                 [ovo-150 Brand]
  Brec   = base layout, keep newest (score = token position)                                                           [ovo-150 Brec]
  DSorig = DeltaS as reproduced in ovo-156 (chunk state change of the linear-attention layers, 4 arrival-time spans, all 6 layers at 1x)
  Q      = question only (no video)
stream150 and bsel are taken verbatim from m156.py (exec of its source text), so the four 8K streams are exactly the ovo-150 / ovo-156 code.
Prompt and scoring as ovo-153 (Video-MME): letters A-E, scores = 5 letter scores (m90lib.lscore5), answer = argmax over the question's own
n options (n = 3, 4 or 5); orders = cyclic rotations k = 0 .. min(n, 4) - 1; main score = original order k = 0. Seed 0 as ovo-153.
Errors: an out-of-memory video writes <video>.oom, any other error writes <video>.err (with the exception), and the part moves on; finished
videos (<video>.jsonl) are always skipped, .oom videos are skipped on GPUs under 70 GB, so a later pass on 80 GB GPUs reruns them.
Review fixes 2026-12-07 (independent review): catch all exceptions per video, reset CAP / m90lib.TRN after an error and free memory outside the
except block; --videos for targeted smoke runs; rows also carry realtime and topic.
Budget sweep (ovo-165b, 2026-12-08; user: test "the smaller the budget, the larger the lead" inside one benchmark): streams base4k / Brand4k
(M = MBUD/2) and base2k / Brand2k (M = MBUD/4), same code with only the schedule min(MBUD // dv, tokens so far) as in m158.py (ovo-158);
--track keeps one duration group. The first base-like stream of a part is checked against stream100 at the same schedule.
Smoke (--smoke N): shortest video, N questions; CHECK = stream150(base) == stream100 bitwise (keys/values, 6 layers) and full has no eviction."""
import os, sys, json, time, argparse, gc
ap = argparse.ArgumentParser(); ap.add_argument('--part', type=int, default=0); ap.add_argument('--nparts', type=int, default=1)
ap.add_argument('--outdir', default='results/r171/vmme'); ap.add_argument('--smoke', type=int, default=0); ap.add_argument('--videos', default=''); ap.add_argument('--track', default='')
ap.add_argument('--streams', default='base')   # 2026-12-07: 8K streams run first (any GPU), full KV + base later on 80 GB
args = ap.parse_args(); sys.argv = [sys.argv[0]]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from m104lib import *
import m100lib, m90lib
QALL.clear(); QALL.update({x['id']: x for x in map(json.loads, open(f'{B}/data/videomme/vmme_stream.jsonl')) if not args.track or x['track'] == args.track}); assert len(QALL) > 0
OD = f'{B}/{args.outdir}'; os.makedirs(OD, exist_ok=True); GPU = torch.cuda.get_device_name(0); JOB = os.environ.get('SLURM_JOB_ID', ''); NODE = os.environ.get('SLURMD_NODENAME', '')
VALL = sorted({QALL[i]['video_rel'] for i in QALL})
need = {v: max(nvis(QALL[i]['realtime']) for i in QALL if QALL[i]['video_rel'] == v) for v in VALL}
order = sorted(VALL, key=lambda v: (-need[v], v)); load_ = [0] * args.nparts; assign = [[] for _ in range(args.nparts)]
for v in order: j = int(np.argmin(load_)); assign[j].append(v); load_[j] += need[v]
vids = args.videos.split(',') if args.videos else [sorted(VALL, key=lambda v: (need[v], v))[0]] if args.smoke else assign[args.part]
assert all(v in need for v in vids), [v for v in vids if v not in need]
GPU_GB = torch.cuda.get_device_properties(0).total_memory / 1e9
SEL = [x for x in args.streams.split(',') if x]; assert set(SEL) <= {'full', 'base', 'Brand', 'Brec', 'DSorig', 'base4k', 'Brand4k', 'base2k', 'Brand2k'} and SEL, SEL
qof = lambda v: sorted(i for i in QALL if QALL[i]['video_rel'] == v)
NL = len(FULL); FBASE = list(m100lib.FACL)
# ---- stream150 + bsel verbatim from m156.py (ovo-156), no other change
_s = open(f'{B}/m156.py').read(); _a = _s.index('NBUCK = 4\n'); _b = _s.index('# ---- C: per-head read-time bias')
_blk = _s[_a:_b]; assert 'def stream150' in _blk and 'def bsel' in _blk and "ret == 'deltas'" in _blk and "ret == 'rand'" in _blk and "ret == 'recent'" in _blk
_blk = _blk[:_blk.index('def rd(')] + _blk[_blk.index('@torch.no_grad()\ndef stream150'):]   # drop m156's LVBench rd / rot (4 letters)
exec(_blk, globals())
VARS = [('base', FBASE, 'score'), ('Brand', FBASE, 'rand'), ('Brec', FBASE, 'recent'), ('DSorig', [1] * NL, 'deltas'),
        ('base4k', FBASE, 'score'), ('Brand4k', FBASE, 'rand'), ('base2k', FBASE, 'score'), ('Brand2k', FBASE, 'rand')]
DV = {'base4k': 2, 'Brand4k': 2, 'base2k': 4, 'Brand2k': 4}   # budget divisor, as m158.py
# ---- prompt / scoring verbatim from m153.py (ovo-153, Video-MME)
INSTR_ = "\nAnswer with the option's letter from the given choices directly."
def sfx(x): return torch.tensor(proc.tokenizer.encode('\n' + x['question'] + '\n' + '\n'.join(f'{"ABCDE"[j]}. {o}' for j, o in enumerate(x['options'])) + INSTR_ + post_q, add_special_tokens=False), device=DEV)
def rd(cache, mp, sid): return [round(float(a), 4) for a in qpass(cache, mp, sid, None, None, lens=False, scorer=m90lib.lscore5)[0]]
def rot(x, k): n = len(x['options']); return dict(x, options=x['options'][k:] + x['options'][:k], gt=(x['gt'] - k) % n)
def ans(sc, n): return int(np.argmax(sc[:n]))
with torch.no_grad(): cq = lm(input_ids=pq[None], position_ids=torch.arange(len(pq), device=DEV).view(1, 1, -1).expand(3, 1, -1), use_cache=True).past_key_values
FIRST = [True]
def one(v):
    t0 = time.time(); V = Vid(v, all_frames=True); assert V.nC == need[v]; Bc = build_inp(V.arr, list(range(V.nC)), V.nC); V.arr = None
    S = build_gpu(Bc); S['ks'] = Bc['ks']; nC = len(S['spans']); P = S['P']; mp = maxpos(S, nC - 1); tim = {}; VCc = vision_all(S); tim['prep'] = round(time.time() - t0, 1)
    qs = qof(v)[:args.smoke] if args.smoke else qof(v); LG = {i: {} for i in qs}; SM = {}; LAY = {}; EV = {}
    NO = {i: min(len(QALL[i]['options']), 4) for i in qs}; SID = {(i, k): sfx(rot(QALL[i], k)) for i in qs for k in range(NO[i])}
    nsched = [min(MBUD, S['spans'][k_][1]) for k_ in range(nC)]; nsec = [0] * nC
    with torch.no_grad():
        for i in qs:
            for k in range(NO[i]): LG[i][f'Q@o{k}'] = rd(cq, len(pq) - 1, SID[(i, k)])
        streams = [('full', [1] * NL, 'score', [10 ** 12] * nC)] + [(n_, f_, r_, nsched if n_ not in DV else [min(MBUD // DV[n_], S['spans'][k_][1]) for k_ in range(nC)]) for n_, f_, r_ in VARS]
        streams = [x for x in streams if x[0] in SEL]
        for name, facl, ret, ns_ in streams:
            t1 = time.time(); cache, lay, st, oscr = stream150(S, 0, VCc, ns_, nsec, facl, ret); tim[f'stream_{name}'] = round(time.time() - t1, 1)
            LAY[name] = [d['old'] for d in lay]; EV[name] = st['n_evict']
            if FIRST[0] and name.startswith('base') and 'stream150_base_eq_stream100' not in SM:
                ref, lay0, st0 = stream100(S, 0, VCc, ns_, nsec); SM['checked_stream'] = name
                SM['stream150_base_eq_stream100'] = bool(all(torch.equal(cache.layers[li].keys, ref.layers[li].keys) and torch.equal(cache.layers[li].values, ref.layers[li].values) for li in FULL)); del ref
            if FIRST[0] and name == 'full': SM['full_no_eviction'] = bool(st['n_evict'] == 0); SM['full_entries_per_layer'] = [int(cache.layers[li].keys.shape[2]) for li in FULL]
            for i in qs:
                for k in range(NO[i]): LG[i][f'{name}@o{k}'] = rd(cache, mp, SID[(i, k)])
            del cache, oscr; torch.cuda.empty_cache()
        if FIRST[0]:
            SM['options_seen'] = sorted({len(QALL[i]['options']) for i in qs})
            SM['pass'] = bool(SM.get('stream150_base_eq_stream100', True) and SM.get('full_no_eviction', True)); print('CHECK', json.dumps(SM), flush=True); FIRST[0] = False
            if not SM['pass']: print('CHECK FAILED, exit 3', flush=True); sys.stdout.flush(); os._exit(3)
    rows = [dict(kind='q', id=i, qid=QALL[i]['qid'], video=v, task=QALL[i]['task'], domain=QALL[i].get('domain'), track=QALL[i]['track'],
                 n=len(QALL[i]['options']), gt=QALL[i]['gt'], realtime=QALL[i]['realtime'], nC=nC, lg=LG[i]) for i in qs]
    vrow = dict(kind='video', video=v, nC=nC, P=P, mp=mp, sec=tim, old_per_layer=LAY, n_evict=EV, smoke=SM, gb_peak=round(torch.cuda.max_memory_allocated() / 1e9, 1),
                gpu=GPU, job=JOB, node=NODE, model=os.environ.get('MEMC_MODEL', ''), facl=FBASE, total=round(time.time() - t0, 1))
    with open(f'{OD}/{v}.jsonl.tmp', 'w') as fo:
        for r_ in rows + [vrow]: fo.write(json.dumps(r_) + '\n')
    os.replace(f'{OD}/{v}.jsonl.tmp', f'{OD}/{v}.jsonl')
    if os.path.exists(f'{OD}/{v}.oom'): os.remove(f'{OD}/{v}.oom')
    print(v, 'chunks', nC, 'q', len(qs), 'sec', tim, 'total', round(time.time() - t0, 1), 'gb', vrow['gb_peak'],
          'right_o0', {n_: sum(ans(r['lg'][n_ + '@o0'], r['n']) == r['gt'] for r in rows) for n_ in ['Q'] + SEL}, flush=True)
    del S; torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
print('videos', len(vids), 'chunks', sum(need[v] for v in vids), 'gpu', GPU, round(GPU_GB, 1), 'GB', 'model', os.environ.get('MEMC_MODEL', ''), 'FACL', FBASE, 'FULL', FULL, 'streams', SEL, flush=True)
for v in vids:
    if os.path.exists(f'{OD}/{v}.jsonl'): continue
    if os.path.exists(f'{OD}/{v}.oom') and GPU_GB < 70: print(v, 'skip: .oom and GPU under 70 GB', flush=True); continue
    err = None
    try: one(v)
    except Exception as e: err = e
    if err is not None:
        kind = 'oom' if isinstance(err, torch.cuda.OutOfMemoryError) else 'err'
        CAP['on'] = False; CAP['H'] = {}; m90lib.TRN['on'] = False
        with open(f'{OD}/{v}.{kind}', 'w') as fo: fo.write(json.dumps(dict(video=v, nC=need[v], gpu=GPU, gpu_gb=round(GPU_GB, 1), job=JOB, node=NODE, t=time.time(), error=repr(err)[:2000])) + '\n')
        print(v, kind.upper(), 'on', GPU, 'chunks', need[v], repr(err)[:300], flush=True)
        err = None; gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
print('ALL_DONE171', flush=True); sys.stdout.flush(); os._exit(0)
