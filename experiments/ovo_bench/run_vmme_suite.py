"""run_vmme_suite.py: same-budget root-cause KV retention evaluation on Video-MME (900 videos, 2,700 MC).

Combines the exact Video-MME prompt/scoring protocol of m171.py (no subtitles, question at video end,
5-letter scorer m90lib.lscore5, 4 cyclic option rotations, seed 0) with the exact same-budget KV
retention engine of m157ck.py / kv_algo.py (visual_shared, delim_only, asym_l3, kf_skel, vnorm).

Decodes each video and runs vision_all ONCE per video, then evaluates all selected retention streams
on the same GPU tensors with strict bitwise stream100 check on first video and exact same-budget parity.

Usage:
  SMT_ROOT=$PWD MEMC_MODEL=$PWD/models/Qwen3.5-9B python run_vmme_suite.py --smoke 1 --outdir results/vmme_9b_smoke
  SMT_ROOT=$PWD MEMC_MODEL=$PWD/models/Qwen3.5-9B python run_vmme_suite.py --outdir results/vmme_9b --lockdir locks/vmme_9b
"""
import os, sys, gc, json, time, argparse, inspect, socket
import numpy as np
import torch

ap = argparse.ArgumentParser()
ap.add_argument('--outdir', required=True)
ap.add_argument('--lockdir', default='')
ap.add_argument('--videos', default='')
ap.add_argument('--track', default='', choices=['', 'short', 'medium', 'long'])
ap.add_argument('--mbud', type=int, default=8192)
ap.add_argument('--smoke', type=int, default=0)
ap.add_argument('--worker-id', default='w0')
ap.add_argument('--reverse', action='store_true')
ap.add_argument('--streams', default='base,Brand,vs_s8,rc_delim_sall,rc_asym_l3,rc_delim_asym_skel15')
args = ap.parse_args()

sys.argv = [sys.argv[0]]
REPO_OB = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, REPO_OB)

import kv_algo
from m104lib import *
from memc3 import _rope as _KV_ROPE
import m100lib, m90lib

# Load Video-MME question stream (verbatim from m171.py)
QALL.clear()
QALL.update({
    x['id']: x
    for x in map(json.loads, open(f'{B}/data/videomme/vmme_stream.jsonl'))
    if not args.track or x['track'] == args.track
})
assert len(QALL) > 0, 'Empty Video-MME question set'

OD = args.outdir if os.path.isabs(args.outdir) else f'{B}/{args.outdir}'
os.makedirs(OD, exist_ok=True)
if args.lockdir:
    os.makedirs(args.lockdir, exist_ok=True)

GPU = torch.cuda.get_device_name(0)
NODE = socket.gethostname()
MODEL_NAME = os.path.basename(os.environ.get('MEMC_MODEL', '').rstrip('/'))
FBASE = list(m100lib.FACL)

VALL = sorted({QALL[i]['video_rel'] for i in QALL})
need = {v: max(nvis(QALL[i]['realtime']) for i in QALL if QALL[i]['video_rel'] == v) for v in VALL}
qof = lambda v: sorted(i for i in QALL if QALL[i]['video_rel'] == v)

# Patch stream100 -> stream157 identically to m157ck.py
_src = kv_algo.patch_stream_kv(kv_algo.patch_stream_source(inspect.getsource(m100lib.stream100)))
m100lib.RETS = kv_algo.RETS
m100lib.RETSC = kv_algo.RETSC
exec(_src, m100lib.__dict__)
stream157 = m100lib.stream157
assert kv_algo.RETS['mode'] == 'score'

# Prompt / scoring verbatim from m171.py / m153.py
INSTR_ = "\nAnswer with the option's letter from the given choices directly."
def sfx(x):
    return torch.tensor(
        proc.tokenizer.encode(
            '\n' + x['question'] + '\n' + '\n'.join(f'{"ABCDE"[j]}. {o}' for j, o in enumerate(x['options'])) + INSTR_ + post_q,
            add_special_tokens=False,
        ),
        device=DEV,
    )
def rd(cache, mp, sid):
    return [round(float(a), 4) for a in qpass(cache, mp, sid, None, None, lens=False, scorer=m90lib.lscore5)[0]]
def rot(x, k):
    n = len(x['options'])
    return dict(x, options=x['options'][k:] + x['options'][:k], gt=(x['gt'] - k) % n)
def ans(sc, n):
    return int(np.argmax(sc[:n]))
def _eq(a, b):
    return bool(all(
        torch.equal(a.layers[li].keys, b.layers[li].keys) and
        torch.equal(a.layers[li].values, b.layers[li].values)
        for li in FULL
    ))

STREAM_SPECS = {
    'base': ('score', 'base', {}),
    'Brand': ('rand', 'base', {}),
    'Brec': ('recent', 'base', {}),
    'vs_s8': ('score', 'visual_shared', dict(nonvis_scale=0.0, sink_tokens=8, shared_all=True)),
    'gvn_sn05': ('score', 'visual_shared', dict(nonvis_scale=0.0, sink_tokens=8, shared_all=True, gate_pow=1.0, vnorm_pow=1.0, snorm_pow=0.5)),
    'rc_delim_sall': ('score', 'visual_shared', dict(nonvis_scale=0.0, sink_tokens=8, shared_all=True, delim_only=True, vnorm_pow=1.0)),
    'rc_asym_l3': ('score', 'visual_shared', dict(nonvis_scale=0.0, sink_tokens=8, shared_all=True, asym_l3=True, vnorm_pow=1.0)),
    'rc_delim_asym_skel15': ('score', 'visual_shared', dict(nonvis_scale=0.0, sink_tokens=8, shared_all=True, delim_only=True, asym_l3=True, kf_skel_frac=0.15, kf_vis=2, vnorm_pow=1.0)),
}

SEL = [x.strip() for x in args.streams.split(',') if x.strip()]
assert set(SEL) <= set(STREAM_SPECS) and SEL, SEL

with torch.no_grad():
    CQ = lm(
        input_ids=pq[None],
        position_ids=torch.arange(len(pq), device=DEV).view(1, 1, -1).expand(3, 1, -1),
        use_cache=True,
    ).past_key_values

if args.videos.strip():
    vids = [x.strip() for x in args.videos.split(',') if x.strip()]
elif args.smoke > 0:
    # Pick a medium/long video (>= 400s) so eviction is exercised in smoke
    long_cands = sorted([v for v in VALL if need[v] >= 400], key=lambda v: (need[v], v))
    vids = [long_cands[0] if long_cands else sorted(VALL, key=lambda v: (-need[v], v))[0]]
else:
    vids = sorted(VALL, key=lambda v: (need[v], v))
if args.reverse:
    vids = list(reversed(vids))

print(f"[{time.strftime('%H:%M:%S')}] {args.worker_id} Video-MME started on {NODE} ({GPU}) model={MODEL_NAME} FACL={FBASE} mbud={args.mbud} vids={len(vids)} streams={SEL}", flush=True)
FIRST = [True]

def one(v):
    t0 = time.time()
    torch.cuda.reset_peak_memory_stats()
    V = Vid(v, all_frames=True)
    assert V.nC == need[v], (v, V.nC, need[v])
    Bc = build_inp(V.arr, list(range(V.nC)), V.nC)
    V.arr = None
    S = build_gpu(Bc)
    S['ks'] = Bc['ks']
    nC = len(S['spans']); P = int(S['P']); mp = maxpos(S, nC - 1)
    VCc = vision_all(S)
    tim = {'prep': round(time.time() - t0, 1)}

    qs = qof(v)[:args.smoke] if args.smoke else qof(v)
    NO = {i: min(len(QALL[i]['options']), 4) for i in qs}
    SID = {(i, k): sfx(rot(QALL[i], k)) for i in qs for k in range(NO[i])}
    LG = {i: {} for i in qs}
    LAY = {}; OVR = {}; EV = {}; KVSTAT = {}; SM = {'mbud': args.mbud, 'model': MODEL_NAME, 'facl': FBASE}
    nsched = [min(args.mbud, S['spans'][k_][1]) for k_ in range(nC)]
    nsec = [0] * nC

    with torch.no_grad():
        for i in qs:
            for k in range(NO[i]):
                LG[i][f'Q@o{k}'] = rd(CQ, len(pq) - 1, SID[(i, k)])

        for name in SEL:
            mode, algo, kw = STREAM_SPECS[name]
            kv_algo.clear_hooks(kv_algo.RETS)
            kv_algo.RETS.update(mode=mode)
            if algo != 'base':
                kv_algo.enable(
                    kv_algo.RETS, algo, kv_algo.RETSC,
                    ids=S['ids'], vtok=VTOK, delim_ids=(VSTART, VEND),
                    spans=S['spans'], lm=lm, rope_fn=_KV_ROPE,
                    **kw,
                )
            t1 = time.time()
            cache, lay, st = stream157(S, 0, VCc, nsched, nsec, facl=FBASE)
            tim[f'stream_{name}'] = round(time.time() - t1, 1)
            LAY[name] = [d['old'] for d in lay]
            OVR[name] = int(st['over_base_max'])
            EV[name] = int(st.get('n_evict', 0))
            if algo != 'base':
                KVSTAT[name] = dict(kv_algo.RETS.get('kv_stats') or {})
            kv_algo.clear_hooks(kv_algo.RETS)

            if FIRST[0] and name == 'base':
                ref, _, _ = stream100(S, 0, VCc, nsched, nsec, facl=FBASE)
                SM['score_eq_stream100'] = _eq(cache, ref)
                del ref; torch.cuda.empty_cache()

            for i in qs:
                for k in range(NO[i]):
                    LG[i][f'{name}@o{k}'] = rd(cache, mp, SID[(i, k)])
            del cache; torch.cuda.empty_cache()

        ref_lay = LAY['base'] if 'base' in LAY else LAY[SEL[0]]
        SM['same_store_size'] = bool(all(LAY[n] == ref_lay for n in SEL))
        SM['over_base_max'] = OVR
        SM['pass'] = bool(SM.get('score_eq_stream100', True) and SM['same_store_size'] and all(x <= 0 for x in OVR.values()))
        if FIRST[0]:
            print('CHECK', json.dumps(SM, default=str), flush=True)
            FIRST[0] = False
            if not SM['pass']:
                print('CHECK FAILED, exit 3', flush=True)
                sys.stdout.flush()
                os._exit(3)
        else:
            assert SM['pass'], f"Budget/check violation on {v}: {SM}"

    rows = [
        dict(kind='q', id=i, qid=QALL[i].get('qid', str(i)), video=v, task=QALL[i]['task'],
             domain=QALL[i].get('domain'), track=QALL[i]['track'], n=len(QALL[i]['options']),
             gt=QALL[i]['gt'], realtime=QALL[i]['realtime'], nC=nC, lg=LG[i])
        for i in qs
    ]
    vrow = dict(
        kind='video', video=v, track=QALL[qs[0]]['track'], nC=nC, P=P, mp=mp, mbud=args.mbud,
        sec=tim, old_per_layer=LAY, n_evict=EV, smoke=SM, kv_stats=KVSTAT,
        gb_peak=round(torch.cuda.max_memory_allocated() / 1e9, 1),
        gpu=GPU, node=NODE, model=MODEL_NAME, facl=FBASE, total=round(time.time() - t0, 1),
    )
    tmp = f'{OD}/{v}.jsonl.tmp.{os.getpid()}'
    with open(tmp, 'w') as fo:
        for r_ in rows + [vrow]:
            fo.write(json.dumps(r_, default=str) + '\n')
    os.replace(tmp, f'{OD}/{v}.jsonl')
    right = {n_: sum(ans(r['lg'][n_ + '@o0'], r['n']) == r['gt'] for r in rows) for n_ in ['Q'] + SEL}
    print(f"[{time.strftime('%H:%M:%S')}] {args.worker_id} {v} ({vrow['track']:6s}) nC={nC:4d} tot={vrow['total']:5.1f}s right_o0={right}", flush=True)
    del S, VCc
    torch.cuda.empty_cache()

for v in vids:
    if os.path.exists(f'{OD}/{v}.jsonl'):
        continue
    lpath = os.path.join(args.lockdir, f'{v}.lock') if args.lockdir else ''
    if lpath:
        try:
            fd = os.open(lpath, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, f"{args.worker_id} {os.getpid()} {time.time()}\n".encode())
            os.close(fd)
        except FileExistsError:
            continue
    try:
        gc.collect(); torch.cuda.empty_cache()
        one(v)
    except Exception as e:
        kind = 'oom' if isinstance(e, torch.cuda.OutOfMemoryError) else 'err'
        CAP['on'] = False; CAP['H'] = {}; m90lib.TRN['on'] = False
        kv_algo.clear_hooks(kv_algo.RETS)
        with open(f'{OD}/{v}.{kind}', 'w') as fo:
            fo.write(json.dumps(dict(video=v, nC=need[v], gpu=GPU, node=NODE, error=repr(e)[:2000])) + '\n')
        print(f"[{time.strftime('%H:%M:%S')}] {args.worker_id} {v} {kind.upper()}: {repr(e)[:200]}", flush=True)
        gc.collect(); torch.cuda.empty_cache()
    finally:
        if lpath:
            try:
                os.remove(lpath)
            except OSError:
                pass

print(f"[{time.strftime('%H:%M:%S')}] {args.worker_id} ALL_DONE_VMME", flush=True)
sys.stdout.flush()
os._exit(0)
