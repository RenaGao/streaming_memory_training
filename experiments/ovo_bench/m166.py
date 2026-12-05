"""ovo-166 / T009 (2026-12-05, no training, no questions): how attention to a token behaves during its first ~10 s, Qwen3.5-2B (MEMC_MODEL),
20 LVBench videos spread over length (20 evenly spaced length quantiles; was 10, doubled 2026-12-05). Diagnostic for designing X, the end of the first-impression (scoring) window.
Code = m164.py stream150 restricted to the base stream (Later-Use Memory: store in layers 3/7/11 at 2x, 15/19/23 prefix + recent window,
later-use score fixed when the token leaves the recent window, top-k per (layer, KV head)) with read-only logging added. The stored entries
must equal m100lib.stream100 bit for bit (smoke check): the logging draws no random numbers and changes no tensor the stream uses.
Per store layer, per KV head, per token (absolute token index):
  A     attention received from chunk (arrival + age), age 1..AMAX, summed over the chunk's sampled queries (128) and the query heads of the
        KV head (= the increment the later-use score gets that chunk); NaN where not logged (after the token left the recent window)
  EV    per chunk: even share = (queries x query heads per KV head) / number of cached keys (what a token gets if attention were uniform)
  SC    attention received from queries at the same spatial cell (same position in the frame grid, both visual), summed over the window
  RF    REFOCUS-style score: per query row, weights below ALPHA / (number of cached keys) set to 0, row renormalised, summed like the score
  U     later-use score when the token leaves the recent window (= the stream's own score)
  MC/N9/N8/BM  at arrival: max cosine of the token's pre-RoPE key (k_proj + k_norm, per KV head) to the keys of the tokens already in the
        recent window; how many of them are above 0.9 / 0.8; token index of the best match
  DROP  chunk at which the token was removed from the store (-1: never stored, or still stored at the end)
Per chunk: CHG = mean over visual cells and KV heads of 1 - cos(pre-RoPE key, same cell in the previous chunk), first store layer (frame change).
Per token: arrival chunk, exit chunk (left the recent window), cell (-1 for text)."""
import os, sys, json, time, argparse
ap = argparse.ArgumentParser(); ap.add_argument('--part', type=int, default=0); ap.add_argument('--nparts', type=int, default=1); ap.add_argument('--outdir', default='results/r166'); ap.add_argument('--smoke', type=int, default=0)
args = ap.parse_args(); sys.argv = [sys.argv[0]]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from m104lib import *
import m100lib, m90lib, memc3
OD = f'{B}/{args.outdir}'; os.makedirs(OD, exist_ok=True); GPU = torch.cuda.get_device_name(0); JOB = os.environ.get('SLURM_JOB_ID', ''); NODE = os.environ.get('SLURMD_NODENAME', '')
VALL = sorted({QALL[i]['video_rel'] for i in QALL}); SIDX = json.load(open(f'{B}/r47_seed_index.json'))
need = {v: max(nvis(QALL[i]['realtime']) for i in QALL if QALL[i]['video_rel'] == v) for v in VALL}
NL = len(FULL); FBASE = list(m100lib.FACL); AMAX = 16; ALPHA = 0.5

def queries_sel(H, li, pos_ids, n=128):
    """memc3.queries verbatim (same random draw), also returning the sampled rows of the chunk."""
    attn = lm.layers[li].self_attn; h = H[li]; L = h.shape[0]; sel = torch.randperm(L, device=DEV)[:n]
    q, _ = torch.chunk(attn.q_proj(h[sel]).view(len(sel), -1, attn.head_dim * 2), 2, dim=-1)
    q = attn.q_norm(q).transpose(0, 1)[None]
    cos, sin = lm.rotary_emb(h[None, sel], pos_ids[:, :, sel]); q, _ = memc3._rope(q, q, cos, sin)
    return q, sel
def keys_pre(H, li):
    """pre-RoPE keys of the current chunk, unit length: (L, NKV, D)."""
    attn = lm.layers[li].self_attn; h = H[li]
    return Fn.normalize(attn.k_norm(attn.k_proj(h).view(h.shape[0], -1, attn.head_dim)).float(), dim=-1)

@torch.no_grad()
def stream166(S, seed, VCc, nsched, nsec, facl):
    """m164 stream150 with ret='score' only (timers removed) + logging. Returns cache, lay, st, log."""
    FACL_ = facl; nstore = sum(1 for f in FACL_ if f > 0); torch.manual_seed(seed)
    nC = len(S['spans']); P = S['P']; cache = fwd(S, 0, P, None); NKV = cache.layers[FULL[0]].keys.shape[1]; NKVH['n'] = NKV
    otok = [torch.zeros(NKV, 0, dtype=torch.long, device=DEV) for _ in FULL]; oscr = [torch.zeros(NKV, 0, device=DEV) for _ in FULL]
    rtok = torch.zeros(0, dtype=torch.long, device=DEV); rchk = torch.zeros(0, dtype=torch.long, device=DEV); ruse = [torch.zeros(NKV, 0, device=DEV) for _ in FULL]
    st = dict(over_base_max=-10 ** 9, n_evict=0); vc = {f: 0 for f in set(FACL_) if f > 0}
    NT = S['spans'][-1][1]
    # ---- logging state (never read by the stream)
    SJ = [j for j in range(NL) if FACL_[j] > 0]
    cell = torch.full((NT,), -1, dtype=torch.long, device=DEV); arr = torch.full((NT,), -1, dtype=torch.long, device=DEV); ext = torch.full((NT,), -1, dtype=torch.long, device=DEV)
    for k_, (a_s, b_s) in enumerate(S['spans']):
        m_ = S['ids'][a_s:b_s] == VTOK; c_ = torch.cumsum(m_.long(), 0) - 1; cell[a_s:b_s] = torch.where(m_, c_, torch.full_like(c_, -1)); arr[a_s:b_s] = k_
    nan = float('nan')
    LG = {j: dict(A=torch.full((NKV, NT, AMAX), nan, device=DEV), SC=torch.zeros(NKV, NT, device=DEV), RF=torch.zeros(NKV, NT, device=DEV),
                  U=torch.full((NKV, NT), nan, device=DEV), MC=torch.full((NKV, NT), nan, dtype=torch.float16, device=DEV),
                  N9=torch.zeros(NKV, NT, dtype=torch.int16, device=DEV), N8=torch.zeros(NKV, NT, dtype=torch.int16, device=DEV),
                  BM=torch.full((NKV, NT), -1, dtype=torch.long, device=DEV), DROP=torch.full((NKV, NT), -1, dtype=torch.int32, device=DEV),
                  EV=torch.zeros(nC, device=DEV), NK=torch.zeros(nC, device=DEV)) for j in SJ}
    KB = {j: torch.zeros(0, NKV, 1, device=DEV) for j in SJ}; KPREV = None; CHG = torch.full((nC,), nan, device=DEV)
    for k in range(nC):
        a, b = S['spans'][k]; S['VC'][k] = VCc[k].to(DEV); CAP['on'] = True; CAP['H'] = {}
        cache = fwd(S, a, b, cache, [k]); CAP['on'] = False; S['VC'].pop(k, None); L = b - a
        nprev = len(rtok)
        rtok = torch.cat([rtok, torch.arange(a, b, device=DEV)]); rchk = torch.cat([rchk, torch.full((L,), k, dtype=torch.long, device=DEV)])
        mrec = torch.cat([torch.ones(nprev, dtype=torch.bool, device=DEV), torch.zeros(L, dtype=torch.bool, device=DEV)])
        H = CAP['H']
        for j, li in enumerate(FULL):
            ruse[j] = torch.cat([ruse[j], torch.zeros(NKV, L, device=DEV)], 1)
            if FACL_[j] == 0: continue
            qv, sel = queries_sel(H, li, S['pos'][:, :, a:b], n=128)
            a_ = att_(qv, cache.layers[li].keys)
            g = LG[j]; Nk = a_.shape[-1]; G = a_.shape[0] // NKV; g['NK'][k] = Nk; g['EV'][k] = G * a_.shape[1] / Nk
            kn = keys_pre(H, li)   # (L, NKV, D)
            if nprev:
                o = P + otok[j].shape[1]; ix = o + mrec.nonzero().squeeze(1)
                got = a_[:, :, ix].sum(1).view(NKV, -1, nprev).sum(1)
                ruse[j][:, mrec] += got
                # -- logging
                tk = rtok[:nprev]; age = k - rchk[:nprev]; ok = (age >= 1) & (age <= AMAX)
                if ok.any(): g['A'][:, tk[ok], age[ok] - 1] = got[:, ok]
                qc = cell[a + sel]; kc = cell[tk]; same = ((qc[:, None] == kc[None]) & (qc[:, None] >= 0)).float()   # (nq, nprev)
                g['SC'][:, tk] += (a_[:, :, ix] * same[None]).sum(1).view(NKV, -1, nprev).sum(1)
                af = a_ * (a_ >= ALPHA / Nk); af = af / af.sum(-1, keepdim=True).clamp_min(1e-30)
                g['RF'][:, tk] += af[:, :, ix].sum(1).view(NKV, -1, nprev).sum(1); del af
                sim = torch.einsum('lhd,mhd->hlm', kn, KB[j])   # (NKV, L, nprev)
                mx, am = sim.max(-1); g['MC'][:, a:b] = mx.half(); g['BM'][:, a:b] = tk[am]
                g['N9'][:, a:b] = (sim > 0.9).sum(-1).short(); g['N8'][:, a:b] = (sim > 0.8).sum(-1).short(); del sim
            KB[j] = torch.cat([KB[j], kn], 0) if KB[j].shape[0] else kn
            if j == SJ[0]:
                vm = cell[a:b] >= 0
                if KPREV is not None and int(vm.sum()) == KPREV.shape[0]: CHG[k] = (1 - (kn[vm] * KPREV).sum(-1)).mean()
                KPREV = kn[vm].clone()
            del a_
        nf = 0
        while True:
            rc = rchk[nf:]; rchunks = torch.unique(rc)
            if len(rc) <= WN or len(rchunks) <= 1: break
            kk = int(rchunks.min()); nf += int((rc == kk).sum())
        lv = rtok[:nf]; nrec = len(rtok) - nf; base = max(0, nsched[k] - P - nrec)
        for f in vc: vc[f] = min(f * base, vc[f] + nf)
        ns = int(nsec[k]); carve = (NL * ns + nstore - 1) // nstore; tot = 0
        newsc = [ruse[j][:, :nf] for j in range(NL)]
        ext[lv] = k
        for j in SJ:
            LG[j]['U'][:, lv] = newsc[j]; KB[j] = KB[j][nf:]
        for j, li in enumerate(FULL):
            Lr = cache.layers[li]; no = otok[j].shape[1]; N_ = Lr.keys.shape[2]; assert N_ == P + no + len(rtok)
            r0 = P + no
            ctok = torch.cat([otok[j], lv[None].expand(NKV, -1)], 1); ccol = torch.cat([P + torch.arange(no, device=DEV)[None].expand(NKV, -1), (r0 + torch.arange(nf, device=DEV))[None].expand(NKV, -1)], 1)
            cscr = torch.cat([oscr[j], newsc[j]], 1)
            f = FACL_[j]; capj = 0 if f == 0 else max(0, min(f * base, vc[f]) - carve); nc_ = ctok.shape[1]
            if nc_ > capj:
                ki = cscr.topk(capj, dim=1).indices if capj > 0 else torch.zeros(NKV, 0, dtype=torch.long, device=DEV); st['n_evict'] += 1
            else: ki = torch.arange(nc_, device=DEV)[None].expand(NKV, -1)
            ki = ki.gather(1, ctok.gather(1, ki).argsort(1))
            if f > 0 and nc_:   # -- logging: removed now = candidates not kept
                D_ = LG[j]['DROP']; D_.scatter_(1, ctok, k); D_.scatter_(1, ctok.gather(1, ki), -1)
            cols = torch.cat([torch.arange(P, device=DEV)[None].expand(NKV, -1), ccol.gather(1, ki), (r0 + nf + torch.arange(nrec, device=DEV))[None].expand(NKV, -1)], 1)
            if cols.shape[1] != N_ or not bool((cols == torch.arange(N_, device=DEV)[None]).all()):
                ix = cols[None, :, :, None]
                Lr.keys = torch.gather(Lr.keys, 2, ix.expand(-1, -1, -1, Lr.keys.shape[-1])); Lr.values = torch.gather(Lr.values, 2, ix.expand(-1, -1, -1, Lr.values.shape[-1]))
            otok[j] = ctok.gather(1, ki); oscr[j] = cscr.gather(1, ki); ruse[j] = ruse[j][:, nf:]; tot += Lr.keys.shape[2]
        rtok = rtok[nf:]; rchk = rchk[nf:]
        btot = sum(P + len(rtok) + (min(f * base, vc[f]) if f > 0 else 0) for f in FACL_); tot += NL * ns
        assert tot <= btot, ('budget', k, tot, btot); st['over_base_max'] = max(st['over_base_max'], tot - btot)
    for j in range(NL): assert bool((otok[j][:, 1:] > otok[j][:, :-1]).all())
    lay = [dict(P=P, old=int(otok[j].shape[1]), rec=len(rtok)) for j in range(NL)]
    # a token removed once can never return, so DROP keeps the chunk of its removal; tokens still stored at the end stay -1
    log = dict(cell=cell, arr=arr, ext=ext, CHG=CHG, LG=LG, SJ=SJ)
    return cache, lay, st, log

def save(v, log, meta):
    out = dict(cell=log['cell'].cpu().numpy().astype(np.int16), arr=log['arr'].cpu().numpy().astype(np.int32), ext=log['ext'].cpu().numpy().astype(np.int32),
               CHG=log['CHG'].cpu().numpy().astype(np.float32))
    for j in log['SJ']:
        for key, t in log['LG'][j].items():
            out[f'L{FULL[j]}_{key}'] = t.cpu().numpy()
    np.savez_compressed(f'{OD}/{v}.tmp.npz', **out); os.replace(f'{OD}/{v}.tmp.npz', f'{OD}/{v}.npz')
    json.dump(meta, open(f'{OD}/{v}.json.tmp', 'w')); os.replace(f'{OD}/{v}.json.tmp', f'{OD}/{v}.json')

srt = sorted(VALL, key=lambda v: need[v]); PICK = [srt[int(round(q * (len(srt) - 1)))] for q in np.linspace(0, 1, 20)]
if args.smoke: PICK = PICK[:1]
PICK = PICK[args.part::args.nparts]
print('videos', PICK, 'gpu', GPU, flush=True)
FIRST = [bool(args.smoke) or args.part == 0]
for v in PICK:
    if os.path.exists(f'{OD}/{v}.npz') and os.path.exists(f'{OD}/{v}.json'): continue
    t0 = time.time(); V = Vid(v, all_frames=True); assert V.nC == need[v]; Bc = build_inp(V.arr, list(range(V.nC)), V.nC); V.arr = None
    S = build_gpu(Bc); S['ks'] = Bc['ks']; nC = len(S['spans']); VCc = vision_all(S)
    nsched = [min(MBUD, S['spans'][k_][1]) for k_ in range(nC)]; nsec = [0] * nC; SM = {}
    t1 = time.time(); cache, lay, st, log = stream166(S, int(SIDX[v]), VCc, nsched, nsec, FBASE); ts = round(time.time() - t1, 1)
    if FIRST[0]:
        ref, _, _ = stream100(S, int(SIDX[v]), VCc, nsched, nsec)
        SM['stream166_eq_stream100'] = bool(all(torch.equal(cache.layers[li].keys, ref.layers[li].keys) and torch.equal(cache.layers[li].values, ref.layers[li].values) for li in FULL)); del ref
        j0 = log['SJ'][0]; g = log['LG'][j0]; done = log['ext'] >= 0
        a_sum = torch.nan_to_num(g['A'][:, done].float()).sum(-1); u = g['U'][:, done]   # A summed over ages == U when no token stays past AMAX
        SM['A_sum_eq_U_maxrel'] = float(((a_sum - u).abs() / u.abs().clamp_min(1e-6)).max())
        SM['max_age_in_window'] = int((log['ext'][done] - log['arr'][done]).max())
        SM['pass'] = bool(SM['stream166_eq_stream100'] and SM['max_age_in_window'] <= AMAX and SM['A_sum_eq_U_maxrel'] < 1e-4)
        print('CHECK', json.dumps(SM), flush=True); FIRST[0] = False
    meta = dict(video=v, nC=nC, P=S['P'], NT=S['spans'][-1][1], store_layers=[FULL[j] for j in log['SJ']], old_per_layer=[d['old'] for d in lay], smoke=SM,
                sec_stream=ts, gb_peak=round(torch.cuda.max_memory_allocated() / 1e9, 1), gpu=GPU, job=JOB, node=NODE, model=os.environ.get('MEMC_MODEL', ''), AMAX=AMAX, ALPHA=ALPHA)
    save(v, log, meta)
    print(v, 'chunks', nC, 'stream_sec', ts, 'total', round(time.time() - t0, 1), flush=True)
    del S, VCc, cache, log; torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
print('ALL_DONE166', flush=True); sys.stdout.flush(); os._exit(0)
