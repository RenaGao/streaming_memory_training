"""Same-budget KV retention evaluation on full LVBench (103 videos, 1,549 q).

Four streams, one placement (m150 base / B1: m100lib.FACL, 8K per layer on average), no segment
section (nsec = 0). Only the retention rule for entries leaving the recent window changes:

  base  = First-Impression (store), the paper score. Mode 'score': frozen first-impression sum u_j, unchanged.
  Brand = Random. Mode 'rand': one uniform number per KV head when the entry leaves the window.
  Brec  = Recent. Mode 'recent': the token position (keeps the newest entries).
  Bsub  = Selected --kv-algo method (see kv_algo.py). With default --kv-algo base, Bsub is
          bitwise identical to base (stream100). With --kv-algo visual_shared, suppresses
          parasitic mid-stream non-visual delimiter sinks (ids != VTOK), pins the opening
          prompt header (--kv-sink-tokens 8), and shares ranking across active store layers
          (plus optional --kv-gate-vnorm, --kv-snorm-pow, and same-sum --kv-facl).

          --reuse-baselines DIR runs only Bsub and copies base/Brand/Brec logits and
          store sizes from a finished jsonl directory (same budget check still runs).
          --kv-smoke-all with --smoke N runs base plus all kv methods in one process.

stream157 is m100lib.stream100 patched via kv_algo.patch_stream_kv: hooks are enabled only for
the selected --kv-algo stream, so base / Brand / Brec stay hook-free and bitwise identical to
m100lib.stream100.

Smoke (--smoke N): shortest video, N questions. On the first video of the process:
  stream157(mode=score, kv_algo=base) == stream100 bitwise (keys and values, every full layer)
  base / Brand / Brec / Bsub keep the same number of stored entries per layer (same budget).
  For ada_budget or custom --kv-facl, per-layer sizes may differ while total slots stay identical.

    export SMT_ROOT=$PWD MEMC_MODEL=$PWD/models/Qwen3.5-2B
    export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
    cd experiments/ovo_bench
    python kv_algo.py                # CPU unit tests, no checkpoint and no dataset
    python m157ck.py --smoke 3 --kv-algo visual_shared
    python m157ck.py --smoke 1 --kv-smoke-all
    python m157ck.py --part 0 --nparts 8 --kv-algo visual_shared --outdir results/r157_vs_s8/lvb
    python an157ck.py results/r157_vs_s8
"""
import os, sys, json, time, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kv_algo
ap = argparse.ArgumentParser()
ap.add_argument('--part', type=int, default=0)
ap.add_argument('--nparts', type=int, default=1)
ap.add_argument('--outdir', default='results/r157/lvb')
ap.add_argument('--smoke', type=int, default=0)
ap.add_argument('--mbud', type=int, default=0, help='Average KV budget per full-attention layer (default 0 uses m104lib.MBUD=8192; e.g. 4096 or 2048).')
ap.add_argument('--videos', default='', help='Optional comma-separated video IDs to evaluate instead of --part/--nparts.')
ap.add_argument('--reuse-baselines', default='', help='Directory of finished jsonl (e.g. results/r157_base/lvb). If set, only Bsub is run and base/Brand/Brec logits are copied.')
ap.add_argument('--kv-algo', choices=['base'] + list(kv_algo.ALGOS), default='base',
                help='Same-budget KV retention method used for the Bsub slot. base (default) is bitwise identical to stream100.')
ap.add_argument('--kv-merge-tau', type=float, default=kv_algo.DEFAULT_TAU)
ap.add_argument('--kv-cov-frac', type=float, default=kv_algo.DEFAULT_COV_FRAC)
ap.add_argument('--kv-ada-lo', type=float, default=kv_algo.DEFAULT_ADA_LO)
ap.add_argument('--kv-ada-hi', type=float, default=kv_algo.DEFAULT_ADA_HI)
ap.add_argument('--kv-nonvis-scale', type=float, default=kv_algo.DEFAULT_NONVIS_SCALE,
                help='For visual_shared: score multiplier on non-visual tokens (ids != VTOK). Default 0.0.')
ap.add_argument('--kv-sink-tokens', type=int, default=kv_algo.DEFAULT_SINK_TOKENS,
                help='For visual_shared: pin the first K stream tokens as attention sinks. Default 8.')
ap.add_argument('--kv-no-shared-all', action='store_true',
                help='For visual_shared: disable cross-layer/head shared ranking (per-head ablation).')
ap.add_argument('--kv-facl', default='',
                help='For visual_shared: optional colon-separated layer budget factors summing to sum(FACL), e.g. 2:3:1:0:0:0.')
ap.add_argument('--kv-gate-vnorm', action='store_true',
                help='For visual_shared: shorthand for --kv-gate-pow 1.0 --kv-vnorm-pow 1.0 (gate_vn).')
ap.add_argument('--kv-gate-pow', type=float, default=kv_algo.DEFAULT_GATE_POW,
                help='For visual_shared: exponent on mean(sigmoid(q_gate)) query weight. Default 0.0 (off).')
ap.add_argument('--kv-vnorm-pow', type=float, default=kv_algo.DEFAULT_VNORM_POW,
                help='For visual_shared: exponent on leaving-token ||V||_2 weight. Default 0.0 (off).')
ap.add_argument('--kv-snorm-pow', type=float, default=kv_algo.DEFAULT_SNORM_POW,
                help='For visual_shared: exponent on soft recent-window attention renormalization (e.g. 0.5 for gvn_sn05). Default 0.0 (off).')
ap.add_argument('--kv-delim-only', action='store_true',
                help='For visual_shared: suppress only <|vision_start|>/<|vision_end|> delimiters while preserving <t.2 seconds> timestamps.')
ap.add_argument('--kv-asym-l3', action='store_true',
                help='For visual_shared: clean L3 via deep-layer consensus while keeping deeper store layers independent per-head for high visual union.')
ap.add_argument('--kv-kf-skel', type=float, default=kv_algo.DEFAULT_KF_SKEL,
                help='For visual_shared: reserve this fraction of store slots for causal Timestamped Keyframe Skeleton (e.g. 0.15). Default 0.0 (off).')
ap.add_argument('--kv-kf-vis', type=int, default=kv_algo.DEFAULT_KF_VIS,
                help='For visual_shared with --kv-kf-skel: spatially-strided visual patches protected per skeleton keyframe. Default 16.')
ap.add_argument('--mcq-cal-log', action='store_true',
                help='Optional inference-side MCQ calibration logging (orthogonal to KV retention): record per-question neutral-option prior logits (q_cal_na/opt/emp) without altering raw logits.')
ap.add_argument('--kv-smoke-all', action='store_true', help='With --smoke, run base plus all kv methods in one process.')
args = ap.parse_args()
KV_GATE_POW = 1.0 if args.kv_gate_vnorm and args.kv_gate_pow == 0.0 else float(args.kv_gate_pow)
KV_VNORM_POW = 1.0 if args.kv_gate_vnorm and args.kv_vnorm_pow == 0.0 else float(args.kv_vnorm_pow)
KV_SNORM_POW = float(args.kv_snorm_pow)
if KV_GATE_POW < 0 or KV_VNORM_POW < 0 or KV_SNORM_POW < 0:
    raise SystemExit('kv-gate-pow / kv-vnorm-pow / kv-snorm-pow must be >= 0')
if args.kv_smoke_all and not args.smoke:
    raise SystemExit('--kv-smoke-all requires --smoke N')
if args.kv_smoke_all and args.kv_algo != 'base':
    raise SystemExit('--kv-smoke-all cannot be combined with a single --kv-algo')
sys.argv = [sys.argv[0]]
from m104lib import *
from memc3 import _rope as _KV_ROPE
import m100lib, inspect
OD = args.outdir if os.path.isabs(args.outdir) else f'{B}/{args.outdir}'; os.makedirs(OD, exist_ok=True)
REUSE = args.reuse_baselines.strip()
if REUSE and not os.path.isabs(REUSE):
    REUSE = f'{B}/{REUSE}'
if REUSE and not os.path.isdir(REUSE):
    raise SystemExit(f'--reuse-baselines is not a directory: {REUSE}')
KV_ALGO = args.kv_algo
KV_SMOKE_ALL = bool(args.kv_smoke_all)
GPU = torch.cuda.get_device_name(0); JOB = os.environ.get('SLURM_JOB_ID', ''); NODE = os.environ.get('SLURMD_NODENAME', '')
VALL = sorted({QALL[i]['video_rel'] for i in QALL}); SIDX = json.load(open(f'{B}/r47_seed_index.json'))
need = {v: max(nvis(QALL[i]['realtime']) for i in QALL if QALL[i]['video_rel'] == v) for v in VALL}
order = sorted(VALL, key=lambda v: (-need[v], v)); load_ = [0] * args.nparts; assign = [[] for _ in range(args.nparts)]
for v in order:
    j = int(np.argmin(load_)); assign[j].append(v); load_[j] += need[v]
# Load-balance is longest-first greedy; process shortest-first within each part.
for j in range(args.nparts):
    assign[j].sort(key=lambda v: (need[v], v))
if args.videos.strip():
    want = [x.strip() for x in args.videos.split(',') if x.strip()]
    unknown = [x for x in want if x not in set(VALL)]
    if unknown:
        raise SystemExit(f'--videos not in LVBench set: {unknown}')
    vids = want
else:
    vids = [sorted(VALL, key=lambda v: need[v])[0]] if args.smoke else assign[args.part]
qof = lambda v: sorted(i for i in QALL if QALL[i]['video_rel'] == v)
FBASE = list(m100lib.FACL)
KV_FACL = kv_algo.parse_facl(args.kv_facl, len(FBASE), sum(FBASE)) if args.kv_facl.strip() else None
if KV_SMOKE_ALL:
    VARS = [('base', 'score')] + [(name, 'score') for name in kv_algo.ALGOS]
else:
    VARS = [('Bsub', 'score')] if REUSE else [('base', 'score'), ('Brand', 'rand'), ('Brec', 'recent'), ('Bsub', 'score')]
_src = kv_algo.patch_stream_source(inspect.getsource(m100lib.stream100))
if KV_ALGO != 'base' or KV_SMOKE_ALL:
    _src = kv_algo.patch_stream_kv(_src)
m100lib.RETS = kv_algo.RETS; m100lib.RETSC = kv_algo.RETSC
exec(_src, m100lib.__dict__); stream157 = m100lib.stream157
assert kv_algo.RETS['mode'] == 'score'
def rd(cache, mp, sid): return [round(float(a), 4) for a in qpass(cache, mp, sid, None, None, lens=False, scorer=lscore)[0]]
def rot(x, k): return dict(x, options=x['options'][k:] + x['options'][:k], gt=(x['gt'] - k) % 4)
def _eq(a, b):
    return bool(all(torch.equal(a.layers[li].keys, b.layers[li].keys) and torch.equal(a.layers[li].values, b.layers[li].values) for li in FULL))
def _same_budget(lay_a, lay_b, algo):
    if lay_a is None or lay_b is None:
        return False
    if algo == 'ada_budget' or (algo == 'visual_shared' and KV_FACL is not None and KV_FACL != FBASE):
        return sum(lay_a) == sum(lay_b)
    return list(lay_a) == list(lay_b)
def _enable_kv(name, ids=None, spans=None):
    """Hooks on only for the kv method stream; paper / Brand / Brec stay hook-free."""
    kv_algo.clear_hooks(kv_algo.RETS)
    use = None
    if KV_SMOKE_ALL and name in kv_algo.ALGOS:
        use = name
    elif (not KV_SMOKE_ALL) and KV_ALGO != 'base' and name == 'Bsub':
        use = KV_ALGO
    if use:
        kv_algo.enable(kv_algo.RETS, use, kv_algo.RETSC, tau=args.kv_merge_tau, cov_frac=args.kv_cov_frac,
                       ada_lo=args.kv_ada_lo, ada_hi=args.kv_ada_hi,
                       nonvis_scale=args.kv_nonvis_scale, sink_tokens=args.kv_sink_tokens,
                       shared_all=(not args.kv_no_shared_all), facl=KV_FACL, ids=ids, vtok=VTOK,
                       gate_pow=KV_GATE_POW, vnorm_pow=KV_VNORM_POW, snorm_pow=KV_SNORM_POW,
                       delim_only=bool(args.kv_delim_only), delim_ids=(VSTART, VEND),
                       asym_l3=bool(args.kv_asym_l3), kf_skel_frac=float(args.kv_kf_skel),
                       kf_vis=int(args.kv_kf_vis), spans=spans,
                       lm=lm, rope_fn=_KV_ROPE)
    return use
def load_baseline(v):
    fp = f'{REUSE}/{v}.jsonl'
    if not os.path.exists(fp):
        raise SystemExit(f'reuse-baselines missing {fp}')
    qs_lg, vrow = {}, None
    for line in open(fp):
        r = json.loads(line)
        if r.get('kind') == 'q':
            qs_lg[r['id']] = r['lg']
        elif r.get('kind') == 'video':
            vrow = r
    if vrow is None:
        raise SystemExit(f'reuse-baselines has no video row in {fp}')
    return qs_lg, vrow
FIRST = [True]
def one(v):
    t0 = time.time(); V = Vid(v, all_frames=True); assert V.nC == need[v]; Bc = build_inp(V.arr, list(range(V.nC)), V.nC)
    V.arr = None
    S = build_gpu(Bc); S['ks'] = Bc['ks']; nC = len(S['spans']); P = S['P']; mp = maxpos(S, nC - 1); tim = {'prep': 0.0}; VCc = vision_all(S); tim['prep'] = round(time.time() - t0, 1)
    qs = qof(v)[:args.smoke] if args.smoke else qof(v); LG = {i: {} for i in qs}; QCAL = {i: {} for i in qs}; mbud_use = int(args.mbud) if args.mbud > 0 else MBUD; SM = {'segments': 0, 'mbud': mbud_use, 'kv_algo': KV_ALGO if not KV_SMOKE_ALL else 'all', 'kv_nonvis_scale': args.kv_nonvis_scale, 'kv_sink_tokens': args.kv_sink_tokens, 'kv_shared_all': (not args.kv_no_shared_all) and (not args.kv_asym_l3), 'kv_delim_only': bool(args.kv_delim_only), 'kv_asym_l3': bool(args.kv_asym_l3), 'kv_kf_skel': float(args.kv_kf_skel), 'kv_kf_vis': int(args.kv_kf_vis), 'kv_facl': KV_FACL, 'kv_gate_pow': KV_GATE_POW, 'kv_vnorm_pow': KV_VNORM_POW, 'kv_snorm_pow': KV_SNORM_POW, 'mcq_cal_log': bool(args.mcq_cal_log)}; LAY = {}; OVR = {}; KVSTAT = {}
    if REUSE:
        SM['reused_baselines'] = REUSE
        base_lg, base_v = load_baseline(v)
        if int(base_v.get('nC', -1)) != int(nC):
            raise SystemExit(f'reuse-baselines nC mismatch for {v}: {base_v.get("nC")} vs {nC}')
        for i in qs:
            if i not in base_lg:
                raise SystemExit(f'reuse-baselines missing question {i} in {v}')
            for name in ('base', 'Brand', 'Brec'):
                for k in range(4):
                    key = f'{name}@o{k}'
                    if key not in base_lg[i]:
                        raise SystemExit(f'reuse-baselines missing {key} for {v} q {i}')
                    LG[i][key] = base_lg[i][key]
        opl = base_v.get('old_per_layer') or {}
        for name in ('base', 'Brand', 'Brec'):
            if name not in opl:
                raise SystemExit(f'reuse-baselines missing old_per_layer.{name} for {v}')
            LAY[name] = opl[name]
            tim[f'stream_{name}'] = 0.0
        ovr0 = (base_v.get('smoke') or {}).get('over_base_max') or {}
        for name in ('base', 'Brand', 'Brec'):
            OVR[name] = ovr0.get(name, 0)
    SID = {(i, k): suffix(rot(QALL[i], k), post_q) for i in qs for k in range(4)}
    QCAL_SID = ({i: {nm: suffix(dict(question=QALL[i]['question'], options=[opt] * 4), post_q)
                     for nm, opt in (('na', 'N/A'), ('opt', 'Option'), ('emp', ''))}
                 for i in qs} if args.mcq_cal_log else {})
    nsched = [min(mbud_use, S['spans'][k_][1]) for k_ in range(nC)]; nsec = [0] * nC
    with torch.no_grad():
        for name, mode in VARS:
            kv_algo.RETS.update(mode=mode)
            used = _enable_kv(name, ids=S['ids'], spans=S['spans'])
            t1 = time.time(); cache, lay, st = stream157(S, int(SIDX[v]), VCc, nsched, nsec, facl=FBASE)
            tim[f'stream_{name}'] = round(time.time() - t1, 1); LAY[name] = [d['old'] for d in lay]; OVR[name] = st['over_base_max']
            if used:
                KVSTAT[name] = dict(kv_algo.RETS.get('kv_stats') or {})
                KVSTAT[name]['kv_algo'] = used
            if FIRST[0] and name == 'base':
                ref, _, _ = stream100(S, int(SIDX[v]), VCc, nsched, nsec, facl=FBASE)
                SM['score_eq_stream100'] = _eq(cache, ref); del ref; torch.cuda.empty_cache()
            for i in qs:
                for k in range(4): LG[i][f'{name}@o{k}'] = rd(cache, mp, SID[(i, k)])
                if args.mcq_cal_log and name in ('base', 'Bsub'):
                    QCAL[i][name] = {nm: rd(cache, mp, QCAL_SID[i][nm]) for nm in ('na', 'opt', 'emp')}
            del cache; torch.cuda.empty_cache()
        if KV_SMOKE_ALL:
            SM['same_store_size'] = bool('base' in LAY and all(_same_budget(LAY[n], LAY['base'], n) for n in kv_algo.ALGOS))
        else:
            if 'base' in LAY and 'Bsub' in LAY:
                SM['same_store_size'] = _same_budget(LAY['Bsub'], LAY['base'], KV_ALGO)
                if KV_ALGO == 'base' and 'Brand' in LAY and 'Brec' in LAY:
                    SM['same_store_size'] = bool(SM['same_store_size'] and LAY['Brand'] == LAY['base'] and LAY['Brec'] == LAY['base'])
            else:
                sizes = [LAY[n] for n in ('base', 'Brand', 'Brec', 'Bsub') if n in LAY]
                SM['same_store_size'] = bool(len(sizes) >= 2 and all(s == sizes[0] for s in sizes))
        SM['over_base_max'] = OVR
        SM['old_sum'] = {n: sum(v) for n, v in LAY.items()}
        SM['kv_stats'] = KVSTAT
        if FIRST[0]:
            if REUSE:
                SM['pass'] = bool(SM['same_store_size'] and OVR.get('Bsub', 0) <= 0)
            else:
                SM['pass'] = bool(SM.get('score_eq_stream100') and SM['same_store_size'] and all(x <= 0 for x in OVR.values()))
            print('CHECK', json.dumps(SM, default=str), flush=True); FIRST[0] = False
    rows = []
    for i in qs:
        rw = dict(kind='q', id=i, video=v, task=QALL[i]['task'], gt=QALL[i]['gt'], nC=nC, lg=LG[i])
        if args.mcq_cal_log and QCAL[i]:
            rw['q_cal'] = QCAL[i]
            pri = QCAL[i].get('Bsub') or QCAL[i].get('base')
            if pri:
                rw['q_cal_na'], rw['q_cal_opt'], rw['q_cal_emp'] = pri['na'], pri['opt'], pri['emp']
        rows.append(rw)
    vrow = dict(kind='video', video=v, nC=nC, P=P, mp=mp, sec=tim, old_per_layer=LAY, smoke=SM, kv_algo=SM['kv_algo'], kv_stats=KVSTAT, gb_peak=round(torch.cuda.max_memory_allocated() / 1e9, 1), gpu=GPU, job=JOB, node=NODE, total=round(time.time() - t0, 1))
    with open(f'{OD}/{v}.jsonl.tmp', 'w') as fo:
        for r_ in rows + [vrow]: fo.write(json.dumps(r_, default=str) + '\n')
    os.replace(f'{OD}/{v}.jsonl.tmp', f'{OD}/{v}.jsonl')
    names = [n for n, _ in VARS]
    if REUSE:
        for n in ('base', 'Brand', 'Brec'):
            if n not in names:
                names = [n] + names if n == 'base' else names + [n]
        if 'Bsub' not in names:
            names.append('Bsub')
    print(v, 'chunks', nC, 'q', len(qs), 'sec', tim, 'total', round(time.time() - t0, 1), 'right_o0', {n: sum(int(np.argmax(r['lg'][n + '@o0'])) == r['gt'] for r in rows) for n in names if all((n + '@o0') in r['lg'] for r in rows)}, 'kv', {k: {kk: vv for kk, vv in d.items() if kk in ('algo', 'n_merged', 'n_prepare', 'last_caps')} for k, d in KVSTAT.items()}, flush=True)
    del S; torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
print('videos', vids, 'reuse', REUSE or False, 'kv_algo', 'all' if KV_SMOKE_ALL else KV_ALGO, flush=True)
for v in vids:
    if not os.path.exists(f'{OD}/{v}.jsonl'): one(v)
print('ALL_DONE157', flush=True); sys.stdout.flush(); os._exit(0)
