"""Video-MME without subtitles (900 videos, 2,700 questions) on Qwen3.5-2B, questions at the video end. Streams, all in one job per video:
  full  = Full KV
  r0    = the method. Up to 510 entries per full-attention layer on average (1,020 per storing layer) are reserved for an unused feature, so the
          store is slightly smaller than in m150.py: one 10-entry slot per 30 s of video, at most 51 slots. The reserved slots stay empty.
  Brec  = Recent, Brand = Random
Scores = 5 letter scores, answer = argmax over the question's own options; main = original option order.
DeltaS is in m160.py."""
import os, sys, json, time, argparse
ap = argparse.ArgumentParser(); ap.add_argument('--part', type=int, default=0); ap.add_argument('--nparts', type=int, default=1); ap.add_argument('--outdir', default='results/r153/vmme'); ap.add_argument('--smoke', type=int, default=0); ap.add_argument('--only8k', type=int, default=0); ap.add_argument('--vlist', default=''); ap.add_argument('--gpu', default='')
args = ap.parse_args(); sys.argv = [sys.argv[0]]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from m104lib import *
import m90lib as _m9
QALL.clear(); QALL.update({x['id']: x for x in map(json.loads, open(f'{B}/data/videomme/vmme_stream.jsonl'))})
OD = f'{B}/{args.outdir}'; os.makedirs(OD, exist_ok=True); STEM = lambda v: v
GPU = torch.cuda.get_device_name(0); JOB = os.environ.get('SLURM_JOB_ID', ''); NODE = os.environ.get('SLURMD_NODENAME', '')
VALL = sorted({QALL[i]['video_rel'] for i in QALL})
need = {v: max(nvis(QALL[i]['realtime']) for i in QALL if QALL[i]['video_rel'] == v) for v in VALL}
order = sorted(VALL, key=lambda v: (-need[v], v)); load_ = [0] * args.nparts; assign = [[] for _ in range(args.nparts)]
for v in order: j = int(np.argmin(load_)); assign[j].append(v); load_[j] += need[v]
vids = [sorted([v for v in VALL if need[v] >= 120], key=lambda v: need[v])[0]] if args.smoke else assign[args.part]
qof = lambda v: sorted(i for i in QALL if QALL[i]['video_rel'] == v)
INSTR_ = "\nAnswer with the option's letter from the given choices directly."
def sfx(x): return torch.tensor(proc.tokenizer.encode('\n' + x['question'] + '\n' + '\n'.join(f'{"ABCDE"[j]}. {o}' for j, o in enumerate(x['options'])) + INSTR_ + post_q, add_special_tokens=False), device=DEV)
def rd(cache, mp, sid, E=None, BZ=None): return [round(float(a), 4) for a in qpass(cache, mp, sid, E, BZ, lens=False, scorer=_m9.lscore5)[0]]
def rot(x, k): n = len(x['options']); return dict(x, options=x['options'][k:] + x['options'][:k], gt=(x['gt'] - k) % n)
# stream100 with the budget check relaxed to the hard cap (6 layers x MBUD): in the first seconds the reserved section can exceed what has left the window
import inspect, m100lib as _m100
_src = inspect.getsource(_m100.stream100).replace('def stream100', 'def stream152').replace("assert tot <= btot, ('budget', k, tot, btot)", "assert tot <= max(btot, NL * MBUD), ('budget', k, tot, btot)")
assert 'max(btot, NL * MBUD)' in _src; exec(_src, _m100.__dict__); stream100 = _m100.stream152
# Brec = keep newest, Brand = random keep; only the retention score of entries
# leaving the recent window changes (RETSC, verbatim from m154g.py). mode 'score' returns the frozen first-impression score unchanged, so full / r0 are as before.
RETS = {'mode': 'score'}
def RETSC(ru, lv, NKV):
    if RETS['mode'] == 'recent': return lv[None].expand(NKV, -1).float()
    if RETS['mode'] == 'rand': return torch.rand(NKV, len(lv), device=DEV)
    return ru
_src4 = _src.replace('def stream152', 'def stream154').replace('cscr = torch.cat([oscr[j], ruse[j][:, :nf]], 1)', 'cscr = torch.cat([oscr[j], RETSC(ruse[j][:, :nf], lv, NKV)], 1)')
assert 'RETSC(' in _src4 and 'max(btot, NL * MBUD)' in _src4; _m100.RETSC = RETSC; exec(_src4, _m100.__dict__); stream100 = _m100.stream154
FIRST = [True]
def one(v):
    t0 = time.time(); V = Vid(v, all_frames=True); assert V.nC == need[v]; Bc = build_inp(V.arr, list(range(V.nC)), V.nC); V.arr = None
    S = build_gpu(Bc); S['ks'] = Bc['ks']; nC = len(S['spans']); P = S['P']; tim = {}; VCc = vision_all(S); tim['prep'] = round(time.time() - t0, 1)
    qs = qof(v)[:args.smoke] if args.smoke else qof(v); LG = {i: {} for i in qs}; SM = {}
    KQ = {}
    for i in qs: KQ.setdefault(nvis(QALL[i]['realtime']) - 1, []).append(i)
    NO = {i: min(len(QALL[i]['options']), 4) for i in qs}; SID = {(i, k): sfx(rot(QALL[i], k)) for i in qs for k in range(NO[i])}
    kends = [min(a + 30, nC) - 1 for a in range(0, nC, 30)]   # one reserved slot per 30 s of video
    def reads(name, k, cache):
        mp = maxpos(S, k)
        for i in KQ.get(k, []):
            for kk in range(NO[i]): LG[i][f'{name}@o{kk}'] = rd(cache, mp, SID[(i, kk)])
    with torch.no_grad():
        for name, facl, nsched, nsec in [x for x in (('full', [1] * len(FULL), [10 ** 12] * nC, [0] * nC),                                               ('r0', None, [min(MBUD, S['spans'][k][1]) for k in range(nC)], nsec_schedule(kends, nC, GWS, GMAX * GWS)), ('Brec', None, [min(MBUD, S['spans'][k][1]) for k in range(nC)], [0] * nC), ('Brand', None, [min(MBUD, S['spans'][k][1]) for k in range(nC)], [0] * nC)) if (not args.only8k or x[0] in ('Brec', 'Brand'))]:
            t1 = time.time(); RETS['mode'] = {'Brec': 'recent', 'Brand': 'rand'}.get(name, 'score')
            def hook(k, cache, name=name):
                if k in KQ: reads(name, k, cache)
            cache, lay, st = stream100(S, 0, VCc, nsched, nsec, hook=hook, facl=facl); tim[f'stream_{name}'] = round(time.time() - t1, 1)
            if name == 'r0': SM['r0_over_base_max'] = st['over_base_max']
            if name == 'full': SM['full_old_per_layer'] = [d['old'] for d in lay]; SM['full_evictions'] = st['n_evict']
            del cache; torch.cuda.empty_cache()
    if FIRST[0]: SM['pass'] = bool(SM.get('full_evictions', 0) == 0); print('CHECK', json.dumps(SM), flush=True); FIRST[0] = False
    rows = [dict(kind='q', id=i, video=v, task=QALL[i]['task'], track=QALL[i]['track'], gt=QALL[i]['gt'], n_opt=len(QALL[i]['options']), realtime=QALL[i]['realtime'], lg=LG[i]) for i in qs]
    vrow = dict(kind='video', video=v, nC=nC, P=P, sec=tim, smoke=SM, gb_peak=round(torch.cuda.max_memory_allocated() / 1e9, 1), gpu=GPU, job=JOB, node=NODE, total=round(time.time() - t0, 1))
    with open(f'{OD}/{STEM(v)}.jsonl.tmp', 'w') as fo:
        for r_ in rows + [vrow]: fo.write(json.dumps(r_) + '\n')
    os.replace(f'{OD}/{STEM(v)}.jsonl.tmp', f'{OD}/{STEM(v)}.jsonl')
    ok = lambda r, k: int(np.argmax(r['lg'][k + '@o0'][:r['n_opt']]) == r['gt'])
    print(v, 'chunks', nC, 'q', len(qs), 'sec', tim, 'total', round(time.time() - t0, 1), 'right_o0', {k: sum(ok(r, k) for r in rows) for k in ('full', 'r0', 'Brec', 'Brand') if k + '@o0' in rows[0]['lg']}, flush=True)
    del S; torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
if args.vlist:   # fill pass: videos answered before the 8K baselines were added, rerun Brec/Brand only on the same GPU type
    VL = [l.strip() for l in open(args.vlist) if l.strip()]; vids = VL[args.part::args.nparts]; assert args.only8k and args.gpu in GPU, ('fill', GPU, args.gpu)
print('videos', len(vids), flush=True)
for v in vids:
    if not os.path.exists(f'{OD}/{STEM(v)}.jsonl'): one(v)
print('ALL_DONE153', flush=True); sys.stdout.flush(); os._exit(0)
