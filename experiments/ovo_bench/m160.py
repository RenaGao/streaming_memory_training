"""DeltaS (our implementation, as DSorig in m156.py) on Video-MME without subtitles (900 videos, 2,700 questions), Qwen3.5-2B, M = 8,192.
One stream, DS. The other Video-MME rows are in m153.py; an160.py joins them by question."""
import os, sys, json, time, argparse
ap = argparse.ArgumentParser(); ap.add_argument('--part', type=int, default=0); ap.add_argument('--nparts', type=int, default=1); ap.add_argument('--outdir', default='results/r160/vmme'); ap.add_argument('--smoke', type=int, default=0); ap.add_argument('--only8k', type=int, default=0); ap.add_argument('--vlist', default=''); ap.add_argument('--gpu', default='')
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
NBUCK = 4
def bsel(sc, ch, cap):
    out = []
    for h in range(sc.shape[0]):
        s_, c_ = sc[h], ch[h]; keepm = torch.zeros(len(s_), dtype=torch.bool, device=s_.device)
        t0, t1 = float(c_.min()), float(c_.max()) + 1.0; edges = torch.linspace(t0, t1, NBUCK + 1, device=s_.device)
        bk = torch.bucketize(c_.float(), edges[1:-1], right=True); q = cap // NBUCK
        for jb in range(NBUCK):
            ix = (bk == jb).nonzero().squeeze(1)
            if len(ix): keepm[ix[s_[ix].argsort(descending=True)[:q]]] = True
        left = cap - int(keepm.sum())
        if left > 0:
            rest = (~keepm).nonzero().squeeze(1); keepm[rest[s_[rest].argsort(descending=True)[:left]]] = True
        out.append(keepm.nonzero().squeeze(1))
    return torch.stack(out)
_srcD = _src.replace('def stream152', 'def stream160')
for a_, b_ in (("    st = dict(over_base_max=-10 ** 9, n_evict=0); vc = {f: 0 for f in set(FACL_) if f > 0}\n", "    st = dict(over_base_max=-10 ** 9, n_evict=0); vc = {f: 0 for f in set(FACL_) if f > 0}\n    LIN = [i for i in range(len(cache.layers)) if getattr(cache.layers[i], 'recurrent_states', None) is not None]; assert len(LIN) == len(cache.layers) - NL, ('LIN', len(LIN))\n    dch = torch.zeros(nC, device=DEV); pchk = torch.full((S['spans'][-1][1],), -1, dtype=torch.long, device=DEV)\n    for k_, (a_s, b_s) in enumerate(S['spans']): pchk[a_s:b_s] = k_\n"),
               ("        cache = fwd(S, a, b, cache, [k]); CAP['on'] = False; S['VC'].pop(k, None); L = b - a\n", "        Sb = {i: cache.layers[i].recurrent_states.clone() for i in LIN}\n        cache = fwd(S, a, b, cache, [k]); CAP['on'] = False; S['VC'].pop(k, None); L = b - a\n        dch[k] = min(float(torch.stack([(cache.layers[i].recurrent_states.float() - Sb[i].float()).norm() / Sb[i].float().norm().clamp_min(1e-12) for i in LIN]).mean()), 1e9); del Sb\n"),
               ("            if FACL_[j] == 0: continue\n            a_ = att_(", "            if True: continue   # DeltaS: no attention scoring\n            a_ = att_("),
               ("            cscr = torch.cat([oscr[j], ruse[j][:, :nf]], 1)", "            cscr = torch.cat([oscr[j], dch[rchk[:nf]][None].expand(NKV, -1)], 1)"),
               ("                ki = cscr.topk(capj, dim=1).indices if capj > 0", "                ki = bsel(cscr, pchk[ctok], capj) if capj > 0"),
               ("    lay = [dict(P=P, old=int(otok[j].shape[1]), rec=len(rtok)) for j in range(NL)]", "    st['dch_mean'] = round(float(dch.mean()), 5); st['dch_std'] = round(float(dch.std()), 5)\n    lay = [dict(P=P, old=int(otok[j].shape[1]), rec=len(rtok)) for j in range(NL)]")):
    assert _srcD.count(a_) == 1, a_[:60]; _srcD = _srcD.replace(a_, b_)
_m100.bsel = bsel; exec(_srcD, _m100.__dict__); streamDS = _m100.stream160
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
    def reads(name, k, cache):
        mp = maxpos(S, k)
        for i in KQ.get(k, []):
            for kk in range(NO[i]): LG[i][f'{name}@o{kk}'] = rd(cache, mp, SID[(i, kk)])
    with torch.no_grad():
        for name, facl, nsched, nsec in [('DS', [1] * len(FULL), [min(MBUD, S['spans'][k][1]) for k in range(nC)], [0] * nC)]:
            t1 = time.time()
            def hook(k, cache, name=name):
                if k in KQ: reads(name, k, cache)
            cache, lay, st = streamDS(S, 0, VCc, nsched, nsec, hook=hook, facl=facl); tim[f'stream_{name}'] = round(time.time() - t1, 1)
            SM['DS_old_per_layer'] = [d['old'] for d in lay]; SM['DS_evictions'] = st['n_evict']; SM['dch_mean'] = st['dch_mean']; SM['dch_std'] = st['dch_std']
            del cache; torch.cuda.empty_cache()
    if FIRST[0]: SM['pass'] = bool(SM['dch_std'] > 0 and all(len(LG[i]) > 0 for i in qs)); print('CHECK', json.dumps(SM), flush=True); FIRST[0] = False
    rows = [dict(kind='q', id=i, video=v, task=QALL[i]['task'], track=QALL[i]['track'], gt=QALL[i]['gt'], n_opt=len(QALL[i]['options']), realtime=QALL[i]['realtime'], lg=LG[i]) for i in qs]
    vrow = dict(kind='video', video=v, nC=nC, P=P, sec=tim, smoke=SM, gb_peak=round(torch.cuda.max_memory_allocated() / 1e9, 1), gpu=GPU, job=JOB, node=NODE, total=round(time.time() - t0, 1))
    with open(f'{OD}/{STEM(v)}.jsonl.tmp', 'w') as fo:
        for r_ in rows + [vrow]: fo.write(json.dumps(r_) + '\n')
    os.replace(f'{OD}/{STEM(v)}.jsonl.tmp', f'{OD}/{STEM(v)}.jsonl')
    ok = lambda r, k: int(np.argmax(r['lg'][k + '@o0'][:r['n_opt']]) == r['gt'])
    print(v, 'chunks', nC, 'q', len(qs), 'sec', tim, 'total', round(time.time() - t0, 1), 'right_o0', {k: sum(ok(r, k) for r in rows) for k in ('DS',) if k + '@o0' in rows[0]['lg']}, flush=True)
    del S; torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
if args.vlist:   # fill pass: videos answered before the 8K baselines were added, rerun Brec/Brand only on the same GPU type
    VL = [l.strip() for l in open(args.vlist) if l.strip()]; vids = VL[args.part::args.nparts]; assert args.only8k and args.gpu in GPU, ('fill', GPU, args.gpu)
print('videos', len(vids), flush=True)
for v in vids:
    if not os.path.exists(f'{OD}/{STEM(v)}.jsonl'): one(v)
print('ALL_DONE160', flush=True); sys.stdout.flush(); os._exit(0)
