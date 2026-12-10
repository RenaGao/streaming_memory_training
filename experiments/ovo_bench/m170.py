"""ovo-170 / T016 step 2 (2026-12-10, no training, offline diagnostic): what does each question read, per token, on the full cache?
Qwen3.5-2B (MEMC_MODEL), the 20 LVBench videos of the T009 log (m166.py pick: 20 evenly spaced length quantiles), all their questions.
Cache: full KV built by m90lib.full_encode (prompt prefix, then 48-chunk prefill blocks, as ovo-115 m115a.py; review 170: the
streamed full cache recomputes the score attention over the whole cache every chunk). Column c = token c (prompt prefix first), the
same token indices as the T009 log.
Reads: rd (qpass + bf16 letter scores, verbatim from m156.py via exec, as m167.py) at the 4 cyclic option orders (accuracy, original
and order-averaged). At the original order a read-only hook in the attention function of the store layers 3/7/11 records, per KV head,
the attention from all question-suffix tokens and the query heads of that KV head onto every cache column (softmax over the whole
cache, computed in float32 per KV head). Nothing the read uses is changed (smoke check qcap_read_eq).
Saved per video: results/r170/<video>.qatt.npz  q<id>_L<li> = (NKV, T - suffix) float32 attention per token; q<id>_tot = per layer
[question-token share, total]; and <video>.jsonl (letter scores per order, video row).
Smoke checks: cache length == number of tokens; the chunk of every token equals the T009 log's arr (log file must exist);
qcap_read_eq (read with the hook == without); out_maxrel (captured weights x values == the attention output the read used, per query
head, max abs diff / max abs output < 2e-2, first video of each task; review 170: a row-sum check alone cannot fail).
Usage: python m170.py --part P --nparts N [--outdir results/r170] [--smoke N]"""
import os, sys, json, time, argparse
ap = argparse.ArgumentParser(); ap.add_argument('--part', type=int, default=0); ap.add_argument('--nparts', type=int, default=1)
ap.add_argument('--outdir', default='results/r170'); ap.add_argument('--smoke', type=int, default=0)
args = ap.parse_args(); sys.argv = [sys.argv[0]]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from m104lib import *
import m100lib, m90lib
OD = f'{B}/{args.outdir}'; os.makedirs(OD, exist_ok=True); GPU = torch.cuda.get_device_name(0); JOB = os.environ.get('SLURM_JOB_ID', ''); NODE = os.environ.get('SLURMD_NODENAME', '')
VALL = sorted({QALL[i]['video_rel'] for i in QALL})
need = {v: max(nvis(QALL[i]['realtime']) for i in QALL if QALL[i]['video_rel'] == v) for v in VALL}
srt = sorted(VALL, key=lambda v: need[v]); PICK = [srt[int(round(q * (len(srt) - 1)))] for q in np.linspace(0, 1, 20)]   # m166.py
if args.smoke: PICK = PICK[:1]
PICK = PICK[args.part::args.nparts]
qof = lambda v: sorted(i for i in QALL if QALL[i]['video_rel'] == v)
NL = len(FULL); STORE = list(FULL[:3])   # store layers of the T009 log (3, 7, 11)
_s = open(f'{B}/m156.py').read(); _a = _s.index('NBUCK = 4\n'); _b = _s.index('# ---- C: per-head read-time bias')
_blk = _s[_a:_b]; assert 'def rd(' in _blk and 'def rot(' in _blk
exec(_blk, globals())   # rd (qpass + lscore), rot: verbatim from m156.py (as m167.py)
assert STORE == [3, 7, 11], STORE
# ---- read-only capture of the question's attention per cache column (store layers, original order only)
QCAP = {'on': False, 'out': {}, 'chk': False, 'o': {}, 'err': 0.0}
def _qcap(li, query, key, value, scaling):
    nq, nk = query.shape[2], key.shape[2]; nc = nk - nq; Hq, Hk = query.shape[1], key.shape[1]; rep = Hq // Hk
    sc_ = scaling if scaling is not None else query.shape[-1] ** -0.5
    i_ = torch.arange(nq, device=query.device)[:, None]; j_ = torch.arange(nk, device=query.device)[None, :]; bad = j_ > nc + i_
    col = torch.zeros(Hk, nc, device=query.device); qt = torch.zeros(Hk, device=query.device); tot = torch.zeros(Hk, device=query.device)
    for h in range(Hk):   # query heads h*rep .. h*rep+rep-1 use KV head h (as repeat_interleave(rep, 1))
        s_ = torch.einsum('rqd,kd->rqk', query[0, h * rep:(h + 1) * rep].float(), key[0, h].float()) * sc_
        s_.masked_fill_(bad[None], float('-inf')); a_ = torch.softmax(s_, -1); del s_
        col[h] = a_[..., :nc].sum((0, 1)); qt[h] = a_[..., nc:].sum(); tot[h] = a_.sum()
        if QCAP['chk']: QCAP['o'].setdefault(li, []).append(torch.einsum('rqk,kd->rqd', a_, value[0, h].float()))   # (rep, nq, D)
        del a_
    QCAP['out'][li] = (col.cpu().numpy(), qt.cpu().numpy(), tot.cpu().numpy(), rep * nq)
_att_prev = m90lib.ALL_ATTENTION_FUNCTIONS[model.config._attn_implementation]
def attn170(module, query, key, value, attention_mask, **kw):
    li = getattr(module, 'layer_idx', None)
    if QCAP['on'] and li in STORE: _qcap(li, query, key, value, kw.get('scaling', getattr(module, 'scaling', None)))
    res = _att_prev(module, query, key, value, attention_mask, **kw)
    if QCAP['on'] and QCAP['chk'] and li in STORE:
        ao = (res[0] if isinstance(res, tuple) else res)[0].float(); mine = torch.cat(QCAP['o'].pop(li), 0)   # (Hq, nq, D)
        if ao.shape[0] != mine.shape[0]: ao = ao.transpose(0, 1)                                              # (nq, Hq, D) -> (Hq, nq, D)
        assert ao.shape == mine.shape, (tuple(ao.shape), tuple(mine.shape))
        QCAP['err'] = max(QCAP['err'], float((ao - mine).abs().max() / ao.abs().max().clamp_min(1e-6)))
    return res
m90lib.ALL_ATTENTION_FUNCTIONS[model.config._attn_implementation] = attn170
FIRST = [True]
def one(v):
    t0 = time.time(); V = Vid(v, all_frames=True); assert V.nC == need[v]; Bc = build_inp(V.arr, list(range(V.nC)), V.nC); V.arr = None
    S = build_gpu(Bc); S['ks'] = Bc['ks']; nC = len(S['spans']); P = S['P']; T = S['spans'][-1][1]; mp = maxpos(S, nC - 1); tim = {}
    VCc = vision_all(S); tim['prep'] = round(time.time() - t0, 1)
    qs = qof(v)[:args.smoke] if args.smoke else qof(v); LG = {i: {} for i in qs}; SM = {}; QZ = {}
    SID = {(i, k): suffix(rot(QALL[i], k), post_q) for i in qs for k in range(4)}
    with torch.no_grad():
        t1 = time.time(); cache = m90lib.full_encode(S, VCc); tim['encode_full'] = round(time.time() - t1, 1)
        SM['cache_len_eq_T'] = bool(all(cache.layers[li].keys.shape[2] == T for li in FULL))
        lg9 = f'{B}/results/r166/{os.path.basename(v).split(".")[0]}.npz'   # T009 log of the same video: same tokens, same chunks
        arr9 = np.full(T, -1, np.int64)
        for k_, (a_s, b_s) in enumerate(S['spans']): arr9[a_s:b_s] = k_
        Z9 = np.load(lg9) if os.path.exists(lg9) else None   # missing log -> check fails
        SM['arr_eq_t009_log'] = bool(Z9 is not None and np.array_equal(Z9['arr'].astype(np.int64), arr9)
                                     and np.array_equal(Z9['cell'] >= 0, (S['ids'][:T] == model.config.video_token_id).cpu().numpy()))
        t1 = time.time(); rs_err = 0.0
        for i in qs:
            QCAP['on'] = True; QCAP['out'] = {}; QCAP['chk'] = FIRST[0]; QCAP['o'] = {}
            try: LG[i]['full@o0'] = rd(cache, mp, SID[(i, 0)])
            finally: QCAP['on'] = False; QCAP['chk'] = False
            assert sorted(QCAP['out']) == STORE, sorted(QCAP['out'])
            for li in STORE:
                col, qt, tot, nrow = QCAP['out'][li]; QZ[f'q{i}_L{li}'] = col; QZ[f'q{i}_L{li}_tot'] = np.stack([qt, tot]).astype(np.float32)
                rs_err = max(rs_err, float(np.max(np.abs(tot - nrow) / nrow)))
            if FIRST[0]: SM.setdefault('qcap_read_eq', 0); SM['qcap_read_eq'] += int(rd(cache, mp, SID[(i, 0)]) == LG[i]['full@o0'])
            for k in range(1, 4): LG[i][f'full@o{k}'] = rd(cache, mp, SID[(i, k)])
        tim['reads'] = round(time.time() - t1, 1); SM['rows_sum_maxrel'] = rs_err; SM['out_maxrel'] = QCAP['err'] if FIRST[0] else None
        del cache; torch.cuda.empty_cache()
    if FIRST[0]:
        SM['qcap_read_eq'] = f"{SM['qcap_read_eq']}/{len(qs)}"
        SM['pass'] = bool(SM['cache_len_eq_T'] and SM['arr_eq_t009_log'] and SM['qcap_read_eq'] == f'{len(qs)}/{len(qs)}' and rs_err < 1e-3 and SM['out_maxrel'] < 2e-2)
        print('CHECK', json.dumps(SM), flush=True); FIRST[0] = False
        if not SM['pass']: sys.exit(3)   # a failed check ends the job with an error: the full run waits on afterok of the smoke job
    stem = os.path.basename(v).split('.')[0]
    np.savez_compressed(f'{OD}/{stem}.qatt.tmp.npz', **QZ); os.replace(f'{OD}/{stem}.qatt.tmp.npz', f'{OD}/{stem}.qatt.npz')
    rows = [dict(kind='q', id=i, video=v, task=QALL[i].get('task'), gt=QALL[i]['gt'], realtime=QALL[i]['realtime'], nC=nC, lg=LG[i]) for i in qs]
    vrow = dict(kind='video', video=v, nC=nC, P=P, T=T, mp=mp, sec=tim, smoke=SM, model=os.environ.get('MEMC_MODEL', ''), gpu=GPU, job=JOB, node=NODE,
                gb_peak=round(torch.cuda.max_memory_allocated() / 1e9, 1), total=round(time.time() - t0, 1))
    with open(f'{OD}/{stem}.jsonl.tmp', 'w') as fo:
        for r_ in rows + [vrow]: fo.write(json.dumps(r_) + '\n')
    os.replace(f'{OD}/{stem}.jsonl.tmp', f'{OD}/{stem}.jsonl')
    print(v, 'chunks', nC, 'tokens', T, 'q', len(qs), 'sec', tim, 'right o0', sum(int(np.argmax(LG[i]['full@o0']) == QALL[i]['gt']) for i in qs),
          'gb_peak', vrow['gb_peak'], flush=True)
    del S; torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
print('videos', PICK, 'chunks', [need[v] for v in PICK], 'gpu', GPU, flush=True)
for v in PICK:
    if os.path.exists(f'{OD}/{os.path.basename(v).split(".")[0]}.jsonl'): continue
    one(v)
