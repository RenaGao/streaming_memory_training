"""ovo-167 (2026-12-09, no training, diagnostic): why do 2B reads pick the first option so often on long videos (issue #10, ovo-165)?
Question: is it the model (2B guesses "A" when lost in a long context) or the read code (qpass in m90lib, used by every 2B table)?
The 9B LVBench run that shows no preference (T001 files, 18% A vs 25% truth) went through the older read (memc.answer, flash attention).
Same 10 long LVBench videos (>= 60 min, evenly spaced by length), same code, run once with MEMC_MODEL = Qwen3.5-2B and once with 9B.
Streams per video, one job (stream150 + bsel + rd + rot verbatim from m156.py, as m165 does): base = Later-Use Memory (B1), Brand = random
retention, same layout and budget. Q = question only. Reads per stream, question and cyclic option order k = 0..3:
  <s>@o<k>      = the read every 2B table uses: m90lib.qpass (explicit-mask SDPA in the full-attention layers) + bf16 letter scores (lscore)
  <s>_f32@o<k>  = same pass, letter scores from the final hidden state x lm_head rows in float32 (no bf16 rounding of the logits)
  <s>_old@o<k>  = the older read of the 9B runs: same cache, same suffix and positions, attention through the model's own path (flash
                  attention 2, m90lib.TRN off), bf16 letter scores
  DIAG[<s>@o<k>] = probability on the letter tokens (softmax over the full vocabulary of the bf16 logits) and the top token
Outcomes (written before the run): 9B new read unbiased and 2B biased -> model limit (report order-averaged scores alongside); new read biased
but old read not, on the same cache -> read-code bug, fix before T004/T003; both reads biased on 2B and 9B -> shared setup (prompt / positions).
Usage: python m167.py --part P --nparts N --outdir results/r167/<model>   (--smoke N: shortest selected video, N questions)"""
import os, sys, json, time, argparse
ap = argparse.ArgumentParser(); ap.add_argument('--part', type=int, default=0); ap.add_argument('--nparts', type=int, default=1)
ap.add_argument('--outdir', default='results/r167/2b'); ap.add_argument('--smoke', type=int, default=0); ap.add_argument('--videos', default='')
args = ap.parse_args(); sys.argv = [sys.argv[0]]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from m104lib import *
import m100lib, m90lib
OD = f'{B}/{args.outdir}'; os.makedirs(OD, exist_ok=True); GPU = torch.cuda.get_device_name(0); JOB = os.environ.get('SLURM_JOB_ID', ''); NODE = os.environ.get('SLURMD_NODENAME', '')
VALL = sorted({QALL[i]['video_rel'] for i in QALL}); SIDX = json.load(open(f'{B}/r47_seed_index.json'))
need = {v: max(nvis(QALL[i]['realtime']) for i in QALL if QALL[i]['video_rel'] == v) for v in VALL}
LONG = sorted([v for v in VALL if need[v] >= 3600], key=lambda v: (need[v], v))
PICK = [LONG[int(round(q * (len(LONG) - 1)))] for q in np.linspace(0, 1, 10)]
vids = args.videos.split(',') if args.videos else ([PICK[0]] if args.smoke else PICK[args.part::args.nparts])
qof = lambda v: sorted(i for i in QALL if QALL[i]['video_rel'] == v)
NL = len(FULL); FBASE = list(m100lib.FACL)
_s = open(f'{B}/m156.py').read(); _a = _s.index('NBUCK = 4\n'); _b = _s.index('# ---- C: per-head read-time bias')
_blk = _s[_a:_b]; assert 'def stream150' in _blk and 'def rd(' in _blk and 'def rot(' in _blk and "ret == 'rand'" in _blk
exec(_blk, globals())   # stream150, bsel, rd (qpass + lscore), rot: verbatim from m156.py (ovo-156, LVBench, 4 letters)
VARS = [('base', FBASE, 'score'), ('Brand', FBASE, 'rand')]
DIAG = {}
W_L = model.lm_head.weight[ALLID].float()   # (n letter ids, d)
def lscore_diag(hn):
    """bf16 letter scores exactly as lscore, plus float32 letter scores, letter probability and the top token (stored in DIAG['last'])."""
    g = model.lm_head(hn).float(); lg = torch.stack([torch.logsumexp(g[..., ALLID][..., p], -1) for p in LPOS], -1)
    g32 = hn.float() @ W_L.T; l32 = torch.stack([torch.logsumexp(g32[..., p], -1) for p in LPOS], -1)
    pr = torch.softmax(g, -1); top = int(g.argmax())
    DIAG['last'] = dict(f32=[round(float(x), 4) for x in l32], mass=round(float(pr[ALLID].sum()), 4), top=proc.tokenizer.decode([top]), top_p=round(float(pr[top]), 4))
    return lg
def rd_diag(cache, mp, sid):
    lg = m90lib.qpass(cache, mp, sid, None, None, lens=False, scorer=lscore_diag)[0]; return [round(float(a), 4) for a in lg], DIAG.pop('last')
def rd_old(cache, mp, sid):
    """same suffix, positions and cache, attention through the model's own path (TRN off: flash attention 2), state restored as in qpass."""
    st_ = m90lib.lin_states(cache); orig = m90lib.kv_of(cache)
    try:
        L = len(sid); e = m90lib.EMB(sid[None]); p = (mp + 1 + torch.arange(L, device=DEV)).view(1, 1, -1).expand(3, 1, -1)
        out = lm(inputs_embeds=e, position_ids=p, past_key_values=cache, use_cache=True); lg = lscore(out.last_hidden_state[0, -1])
    finally:
        m90lib.set_kv(cache, orig); m90lib.set_lin(cache, st_)
    return [round(float(a), 4) for a in lg]
with torch.no_grad(): cq = lm(input_ids=pq[None], position_ids=torch.arange(len(pq), device=DEV).view(1, 1, -1).expand(3, 1, -1), use_cache=True).past_key_values
FIRST = [True]
def one(v):
    t0 = time.time(); V = Vid(v, all_frames=True); assert V.nC == need[v]; Bc = build_inp(V.arr, list(range(V.nC)), V.nC); V.arr = None
    S = build_gpu(Bc); S['ks'] = Bc['ks']; nC = len(S['spans']); P = S['P']; mp = maxpos(S, nC - 1); tim = {}; VCc = vision_all(S); tim['prep'] = round(time.time() - t0, 1)
    qs = qof(v)[:args.smoke] if args.smoke else qof(v); LG = {i: {} for i in qs}; DG = {i: {} for i in qs}; SM = {}; LAY = {}
    SID = {(i, k): suffix(rot(QALL[i], k), post_q) for i in qs for k in range(4)}; nsched = [min(MBUD, S['spans'][k_][1]) for k_ in range(nC)]; nsec = [0] * nC
    with torch.no_grad():
        for i in qs:
            for k in range(4): LG[i][f'Q@o{k}'], DG[i][f'Q@o{k}'] = rd_diag(cq, len(pq) - 1, SID[(i, k)])
        for name, facl, ret in VARS:
            t1 = time.time(); cache, lay, st, oscr = stream150(S, int(SIDX[v]), VCc, nsched, nsec, facl, ret); tim[f'stream_{name}'] = round(time.time() - t1, 1); LAY[name] = [d['old'] for d in lay]
            if FIRST[0] and name == 'base':
                ref, _, _ = stream100(S, int(SIDX[v]), VCc, nsched, nsec)
                SM['stream150_base_eq_stream100'] = bool(all(torch.equal(cache.layers[li].keys, ref.layers[li].keys) and torch.equal(cache.layers[li].values, ref.layers[li].values) for li in FULL)); del ref
            for i in qs:
                for k in range(4):
                    a_ = rd(cache, mp, SID[(i, k)]); b_, d_ = rd_diag(cache, mp, SID[(i, k)]); LG[i][f'{name}@o{k}'] = a_; LG[i][f'{name}_f32@o{k}'] = d_['f32']; DG[i][f'{name}@o{k}'] = d_
                    LG[i][f'{name}_old@o{k}'] = rd_old(cache, mp, SID[(i, k)])
                    if FIRST[0]: SM.setdefault('rd_diag_eq_rd', 0); SM['rd_diag_eq_rd'] += int(a_ == b_)
            del cache, oscr; torch.cuda.empty_cache()
        if FIRST[0]:
            n_ = len(qs) * 4 * len(VARS); SM['rd_diag_eq_rd'] = f"{SM['rd_diag_eq_rd']}/{n_}"
            SM['pass'] = bool(SM['stream150_base_eq_stream100'] and SM['rd_diag_eq_rd'] == f'{n_}/{n_}'); print('CHECK', json.dumps(SM), flush=True); FIRST[0] = False
    rows = [dict(kind='q', id=i, video=v, task=QALL[i].get('task'), gt=QALL[i]['gt'], realtime=QALL[i]['realtime'], nC=nC, lg=LG[i], diag=DG[i]) for i in qs]
    vrow = dict(kind='video', video=v, nC=nC, P=P, mp=mp, sec=tim, old_per_layer=LAY, smoke=SM, model=os.environ.get('MEMC_MODEL', ''), gpu=GPU, job=JOB, node=NODE,
                gb_peak=round(torch.cuda.max_memory_allocated() / 1e9, 1), total=round(time.time() - t0, 1))
    with open(f'{OD}/{v}.jsonl.tmp', 'w') as fo:
        for r_ in rows + [vrow]: fo.write(json.dumps(r_) + '\n')
    os.replace(f'{OD}/{v}.jsonl.tmp', f'{OD}/{v}.jsonl')
    first = {n_: sum(int(np.argmax(r['lg'][n_ + '@o0'])) == 0 for r in rows) for n_ in ['Q', 'base', 'base_old', 'Brand', 'Brand_old']}
    print(v, 'chunks', nC, 'q', len(qs), 'sec', tim, 'picks A at o0', first, flush=True)
    del S; torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
print('videos', vids, 'chunks', [need[v] for v in vids], 'gpu', GPU, flush=True)
for v in vids:
    if os.path.exists(f'{OD}/{v}.jsonl'): continue
    one(v)
