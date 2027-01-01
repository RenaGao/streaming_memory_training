"""gemma_rc.py: same-budget root-cause KV retention study on Gemma 4 E4B.

Evaluates mechanistically motivated, training-free, zero-external-model KV
retention interventions on Gemma 4 E4B (google/gemma-4-E4B-it) under the exact
same streaming budget (M = 8,192 per owning full-attention layer 5/11/17/23;
recent window WN = 1,024; 1 fps; 4 cyclic option orders) as gemma1.py.

Diagnostic motivation (5-video LVBench audit of vanilla First-Impression on Gemma 4 E4B):
  1. Gemma 4 applies parameter-free V-RMSNorm to all value vectors, so ||V||_2 is
     constant (~sqrt(512) = 22.63) across visual and non-visual tokens; value-norm
     weighting is architecturally inert on Gemma 4.
  2. Structural non-visual sinks (<|image> BOI, <image|> EOI, and MM:SS timestamps)
     crowd out visual patches and worsen with video duration, concentrating most
     heavily in layer 23 (31.6-35%+ non-visual, including 12-16%+ EOI) because
     layers 23/29/35/41 all read from layer 23's KV cache, whereas middle layer 17
     remains the cleanest visual evidence store (85-92% visual).
  3. Across the 4 owning layers and 2 KV heads, independent selection expands
     4-layer visual union by 2.4-3.5x over a single layer, explaining why naive
     cross-layer sharing hurts Gemma 4 E4B (-3.2 pp, gemma2b.py).

Same-budget retention rules (all paired in one video decode + ViT pass):
  Q                    Question only (no video).
  ours                 Vanilla First-Impression Memory (bitwise identical to gemma1.py).
  rand                 Uniform random score at window exit (same seed 0 as gemma1.py).
  rc_delim             Mask BOI/EOI structural delimiters to -1e9; keep MM:SS timestamps
                       and per-layer/per-head independence.
  rc_nonvis0           Mask all non-visual tokens (BOI/EOI/MM:SS) to -1e9; per-layer/head
                       ablation testing the timestamp-anchor hypothesis on Gemma 4.
  rc_asym_l23          Mask BOI/EOI on all owning layers; keep L5/L11/L17 independent;
                       rescue clogged readout-owning layer L23 with mean clean visual
                       consensus from single-reader middle layers L11 + L17.
  rc_delim_asym_skel15 rc_asym_l23 + causal 15% Timestamped Keyframe Skeleton (MM:SS
                       timestamps + 2 spatially-strided visual patches per uniformly
                       spaced skeleton frame, strictly within cap and excluding BOI/EOI).

Usage:
  python gemma_rc.py --unit-test
  python gemma_rc.py --bench lvbench --smoke 1 --outdir results/gemma_rc_smoke
  python gemma_rc.py --bench lvbench --part 0 --nparts 8 --outdir results/gemma_rc_lvb
"""
import os
import sys
import gc
import json
import time
import math
import argparse
import numpy as np
import torch


VALID_RULES = (
    'ours',
    'rand',
    'rc_delim',
    'rc_nonvis0',
    'rc_asym_l23',
    'rc_delim_asym_skel15',
)
SINK_FLOOR = -1e9
DEFAULT_SKEL_FRAC = 0.15
DEFAULT_SKEL_KVIS = 2


def build_gemma_skeleton_maps(fid_list, prefix_len, vid_id, boi_id, eoi_id, k_vis=DEFAULT_SKEL_KVIS):
    """Precompute global token-id, frame-index, and skeleton-token lookup arrays.

    Skeleton tokens for each frame comprise:
      - Non-visual, non-delimiter tokens (exact MM:SS timestamp tokens).
      - Up to k_vis spatially-strided visual patch tokens (VID).
    BOI and EOI structural delimiters are strictly excluded from the skeleton.
    """
    pos2id = [0] * prefix_len
    pos2fr = [-1] * prefix_len
    skel = [False] * prefix_len
    for fi, ids in enumerate(fid_list):
        vis_idx = [p for p, t in enumerate(ids) if t == vid_id]
        chosen_vis = set()
        if vis_idx and k_vis > 0:
            if len(vis_idx) <= k_vis:
                chosen_vis = set(vis_idx)
            else:
                # Evenly strided across the frame's spatial patches
                step = len(vis_idx) / float(k_vis)
                chosen_vis = {vis_idx[int(i * step + step * 0.5)] for i in range(k_vis)}
        for p, t in enumerate(ids):
            pos2id.append(int(t))
            pos2fr.append(fi)
            is_ts = (t != vid_id) and (t != boi_id) and (t != eoi_id)
            skel.append(bool(is_ts or (p in chosen_vis)))
    return (
        torch.tensor(pos2id, dtype=torch.long),
        torch.tensor(pos2fr, dtype=torch.long),
        torch.tensor(skel, dtype=torch.bool),
    )


def score_leaving_gemma(rule, ruse_leaving, lv_ids, vid_id, boi_id, eoi_id, rand_gen=None):
    """Compute leaving-token scores for all owning layers (list of (NKV, nf) float32 tensors).

    Args:
      rule: One of VALID_RULES.
      ruse_leaving: List of 4 tensors of shape (NKV, nf), raw first-impression sums for OWN_G=[5,11,17,23].
      lv_ids: 1D LongTensor of length nf, token IDs of the leaving tokens.
      vid_id, boi_id, eoi_id: Integer token IDs for VID, BOI, EOI.
      rand_gen: Optional torch.Generator for rule == 'rand'.
    """
    n_layers = len(ruse_leaving)
    nkv, nf = ruse_leaving[0].shape
    dev = ruse_leaving[0].device

    if rule == 'ours':
        return [r for r in ruse_leaving]
    if rule == 'rand':
        return [torch.rand(nkv, nf, device=dev, generator=rand_gen) for _ in range(n_layers)]

    is_delim = (lv_ids == boi_id) | (lv_ids == eoi_id)
    is_nonvis = (lv_ids != vid_id)

    if rule == 'rc_delim':
        return [r.masked_fill(is_delim[None], SINK_FLOOR) for r in ruse_leaving]

    if rule == 'rc_nonvis0':
        return [r.masked_fill(is_nonvis[None], SINK_FLOOR) for r in ruse_leaving]

    if rule in ('rc_asym_l23', 'rc_delim_asym_skel15'):
        out = [r.masked_fill(is_delim[None], SINK_FLOOR) for r in ruse_leaving]
        if n_layers >= 4:
            # Rescue readout-shared L23 (index 3) via clean middle-layer consensus (L11=1, L17=2).
            # Both L11 and L17 have exactly 1 reader layer, so their raw first-impression sums share
            # identical natural scale and preserve inter-frame salience.
            cons = 0.5 * (ruse_leaving[1] + ruse_leaving[2])
            out[3] = cons.masked_fill(is_delim[None], SINK_FLOOR)
        return out

    raise ValueError(f'Unknown rule: {rule}')


def select_store_gemma(rule, ctok, cscr, cap, pos2fr, skel_mask, skel_frac=DEFAULT_SKEL_FRAC):
    """Select exact ``cap`` store indices per KV head, sorted in ascending stream order.

    For ``rc_delim_asym_skel15``, reserves up to ``int(cap * skel_frac)`` slots for a
    causal uniform-stride Timestamped Keyframe Skeleton (strictly within ``cap``) and
    fills the remaining slots by top-k score. All other rules perform standard per-head top-k.
    """
    nkv, nc = ctok.shape
    if nc <= cap:
        return torch.arange(nc, device=ctok.device)[None].expand(nkv, -1)

    if rule != 'rc_delim_asym_skel15' or skel_frac <= 0.0:
        ki = cscr.topk(cap, dim=1).indices
        return ki.gather(1, ctok.gather(1, ki).argsort(1))

    skel_budget = int(cap * skel_frac)
    if skel_budget <= 0:
        ki = cscr.topk(cap, dim=1).indices
        return ki.gather(1, ctok.gather(1, ki).argsort(1))

    ki_heads = []
    for h in range(nkv):
        tok_h = ctok[h]
        scr_h = cscr[h]
        fr_h = pos2fr[tok_h]
        is_sk = skel_mask[tok_h] & (fr_h >= 0)
        sk_idx = torch.nonzero(is_sk, as_tuple=False).squeeze(-1)

        chosen_sk = torch.empty(0, dtype=torch.long, device=ctok.device)
        if sk_idx.numel() > 0:
            sk_frs = fr_h[sk_idx]
            uniq_frs, inv = torch.unique(sk_frs, sorted=True, return_inverse=True)
            n_ufr = int(uniq_frs.numel())
            # Estimate average skeleton tokens per available frame
            toks_per_fr = max(1.0, float(sk_idx.numel()) / float(n_ufr))
            max_frs = max(1, int(skel_budget // toks_per_fr))
            if n_ufr <= max_frs:
                sel_mask = is_sk
            else:
                pick_pos = torch.linspace(0, n_ufr - 1, steps=max_frs, device=ctok.device).round().long()
                keep_u = torch.zeros(n_ufr, dtype=torch.bool, device=ctok.device)
                keep_u[pick_pos] = True
                sel_mask = torch.zeros(nc, dtype=torch.bool, device=ctok.device)
                sel_mask[sk_idx] = keep_u[inv]
            chosen_sk = torch.nonzero(sel_mask, as_tuple=False).squeeze(-1)
            if chosen_sk.numel() > skel_budget:
                # Truncate deterministically by uniform stride within skeleton candidates
                stride_ix = torch.linspace(0, chosen_sk.numel() - 1, steps=skel_budget, device=ctok.device).round().long()
                chosen_sk = chosen_sk[stride_ix]

        rem = cap - int(chosen_sk.numel())
        if rem > 0:
            scr_rem = scr_h.clone()
            if chosen_sk.numel() > 0:
                scr_rem[chosen_sk] = -1e18
            top_rem = scr_rem.topk(rem, dim=0).indices
            ki_h = torch.cat([chosen_sk, top_rem], dim=0)
        else:
            ki_h = chosen_sk[:cap]

        # Restore strict ascending stream order
        ki_h = ki_h[tok_h[ki_h].argsort()]
        ki_heads.append(ki_h)

    return torch.stack(ki_heads, dim=0)


def compute_store_diag(otok_list, own_g, pos2id, pos2fr, vid_id, boi_id, eoi_id, n_frames):
    """Compute exact per-layer token composition and 4-layer visual union diagnostics."""
    total_vis = int((pos2id == vid_id).sum())
    all_vis = set()
    all_fr = set()
    layers = {}
    for j, li in enumerate(own_g):
        toks = otok_list[j]
        ids_k = pos2id[toks]
        frs_k = pos2fr[toks]
        n_tot = max(1, int(ids_k.numel()))
        n_vid = int((ids_k == vid_id).sum())
        n_boi = int((ids_k == boi_id).sum())
        n_eoi = int((ids_k == eoi_id).sum())
        n_ts = n_tot - n_vid - n_boi - n_eoi
        vis_pos = set(toks[ids_k == vid_id].cpu().tolist())
        vis_fr = set(frs_k[ids_k == vid_id].cpu().tolist())
        all_vis |= vis_pos
        all_fr |= vis_fr
        layers[str(li)] = dict(
            cap=int(toks.shape[1]),
            vid_pct=round(100.0 * n_vid / n_tot, 1),
            boi_pct=round(100.0 * n_boi / n_tot, 1),
            eoi_pct=round(100.0 * n_eoi / n_tot, 1),
            ts_pct=round(100.0 * n_ts / n_tot, 1),
            nonvis_pct=round(100.0 * (n_tot - n_vid) / n_tot, 1),
            uniq_vis_pct=round(100.0 * len(vis_pos) / max(1, total_vis), 1),
            uniq_fr_pct=round(100.0 * len(vis_fr) / max(1, n_frames), 1),
        )
    return dict(
        union_vis_pct=round(100.0 * len(all_vis) / max(1, total_vis), 1),
        union_fr_pct=round(100.0 * len(all_fr) / max(1, n_frames), 1),
        layers=layers,
    )


def run_unit_tests():
    """CPU unit tests verifying same-budget parity, masking, asymmetric rescue, and skeleton."""
    torch.manual_seed(42)
    VID, BOI, EOI = 258884, 255999, 258882
    P = 4
    n_frames = 40
    # Synthetic frames: 5 timestamp tokens + BOI + 16 VID + EOI = 23 tokens/frame
    fid_list = [[100, 101, 102, 103, 104, BOI] + [VID] * 16 + [EOI] for _ in range(n_frames)]
    pos2id, pos2fr, skel_mask = build_gemma_skeleton_maps(fid_list, P, VID, BOI, EOI, k_vis=2)
    tot = P + n_frames * 23
    assert len(pos2id) == tot and len(pos2fr) == tot and len(skel_mask) == tot
    # Check BOI/EOI never in skeleton
    assert not bool((skel_mask & ((pos2id == BOI) | (pos2id == EOI))).any())
    # Check exact skeleton count per frame: 5 ts + 2 vis = 7
    assert int(skel_mask.sum()) == n_frames * 7

    # Test score_leaving_gemma across all rules
    nkv, nf = 2, 23 * 5
    lv_pos = torch.arange(P, P + nf)
    lv_ids = pos2id[lv_pos]
    ruse = [torch.rand(nkv, nf) + 0.1 for _ in range(4)]
    # Plant massive sink scores on BOI/EOI/ts in L23
    ruse[3][:, lv_ids == EOI] = 99.0
    ruse[3][:, lv_ids == BOI] = 88.0
    ruse[3][:, (lv_ids != VID) & (lv_ids != BOI) & (lv_ids != EOI)] = 77.0

    sc_ours = score_leaving_gemma('ours', ruse, lv_ids, VID, BOI, EOI)
    assert all(torch.equal(a, b) for a, b in zip(sc_ours, ruse))

    sc_delim = score_leaving_gemma('rc_delim', ruse, lv_ids, VID, BOI, EOI)
    for j in range(4):
        assert bool((sc_delim[j][:, (lv_ids == BOI) | (lv_ids == EOI)] == SINK_FLOOR).all())
        assert bool((sc_delim[j][:, lv_ids == VID] > 0).all())
        ts_m = (lv_ids != VID) & (lv_ids != BOI) & (lv_ids != EOI)
        assert bool((sc_delim[j][:, ts_m] > 0).all())

    sc_nv0 = score_leaving_gemma('rc_nonvis0', ruse, lv_ids, VID, BOI, EOI)
    for j in range(4):
        assert bool((sc_nv0[j][:, lv_ids != VID] == SINK_FLOOR).all())
        assert bool((sc_nv0[j][:, lv_ids == VID] > 0).all())

    sc_asym = score_leaving_gemma('rc_asym_l23', ruse, lv_ids, VID, BOI, EOI)
    for j in (0, 1, 2):
        assert torch.equal(sc_asym[j], sc_delim[j])
    expected_l23 = (0.5 * (ruse[1] + ruse[2])).masked_fill(((lv_ids == BOI) | (lv_ids == EOI))[None], SINK_FLOOR)
    assert torch.allclose(sc_asym[3], expected_l23)
    # Verify L23's planted 77.0 timestamp sinks were eliminated by L11+L17 consensus!
    assert float(sc_asym[3].max()) < 5.0

    # Test select_store_gemma strict same-budget & monotonicity across all rules
    nc = n_frames * 23
    ctok = torch.arange(P, P + nc)[None].expand(nkv, -1)
    cscr = torch.rand(nkv, nc)
    cap = 200
    for rule in VALID_RULES:
        ki = select_store_gemma(rule, ctok, cscr, cap, pos2fr, skel_mask, skel_frac=0.15)
        assert ki.shape == (nkv, cap), (rule, ki.shape)
        for h in range(nkv):
            kept_toks = ctok[h][ki[h]]
            # Strict ascending order & uniqueness
            assert bool((kept_toks[1:] > kept_toks[:-1]).all()), f"non-monotonic {rule}"
            assert int(kept_toks.unique().numel()) == cap, f"duplicate {rule}"
            if rule == 'rc_delim_asym_skel15':
                kept_fr = pos2fr[kept_toks]
                # Skeleton spans early AND late frames
                assert int(kept_fr.min()) <= 5 and int(kept_fr.max()) >= n_frames - 6
                # No BOI/EOI forced by skeleton
                assert int((skel_mask[kept_toks]).sum()) >= int(cap * 0.10)

    # Edge case: nc <= cap
    ki_small = select_store_gemma('rc_delim_asym_skel15', ctok[:, :50], cscr[:, :50], 200, pos2fr, skel_mask)
    assert ki_small.shape == (nkv, 50)

    print('GEMMA_RC_UNIT_TESTS_PASSED (all 6 rules + invariants verified)')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--unit-test', action='store_true', help='Run CPU unit tests and exit')
    ap.add_argument('--bench', default='lvbench', choices=['lvbench', 'videomme'])
    ap.add_argument('--vset', default='all', choices=['sub20', 'all'])
    ap.add_argument('--part', type=int, default=0)
    ap.add_argument('--nparts', type=int, default=1)
    ap.add_argument('--videos', default='', help='Optional comma-separated video IDs')
    ap.add_argument('--outdir', default='results/gemma_rc/lvb')
    ap.add_argument('--lockdir', default='', help='Optional atomic lock directory for multi-worker queue')
    ap.add_argument('--reverse', action='store_true')
    ap.add_argument('--smoke', type=int, default=0, help='If >0, run shortest video with first N questions')
    ap.add_argument('--maxsec', type=int, default=0)
    ap.add_argument('--M', type=int, default=8192)
    ap.add_argument('--skel-frac', type=float, default=DEFAULT_SKEL_FRAC)
    ap.add_argument('--skel-kvis', type=int, default=DEFAULT_SKEL_KVIS)
    ap.add_argument('--streams', default='ours,rand,rc_delim,rc_nonvis0,rc_asym_l23,rc_delim_asym_skel15')
    args = ap.parse_args()

    if args.unit_test:
        run_unit_tests()
        return

    from decord import VideoReader, cpu as dcpu
    from transformers import AutoProcessor, AutoModelForMultimodalLM
    from transformers.video_utils import VideoMetadata

    B = os.path.dirname(os.path.abspath(__file__))
    MP = os.environ.get('GEMMA_MODEL', 'models/gemma-4-E4B-it')
    DEV = 'cuda'
    WN = 1024
    NCHK = 32
    torch.set_grad_enabled(False)
    OD = args.outdir if os.path.isabs(args.outdir) else f'{B}/{args.outdir}'
    os.makedirs(OD, exist_ok=True)
    if args.lockdir:
        os.makedirs(args.lockdir, exist_ok=True)

    SEL = [x.strip() for x in args.streams.split(',') if x.strip()]
    assert set(SEL) <= set(VALID_RULES) and SEL, SEL

    pr = AutoProcessor.from_pretrained(MP)
    tok = pr.tokenizer
    model = AutoModelForMultimodalLM.from_pretrained(MP, dtype=torch.bfloat16, attn_implementation='eager').to(DEV).eval()
    base = model.model
    LM = base.language_model
    EMB = LM.embed_tokens
    TC = model.config.text_config
    LT = list(TC.layer_types)
    NLAY = len(LT)
    FS = NLAY - TC.num_kv_shared_layers
    OWN_G = [i for i in range(FS) if LT[i] == 'full_attention']
    OWN_S = [i for i in range(FS) if LT[i] != 'full_attention']
    READERS = {li: [li] for li in OWN_G}
    READERS[OWN_G[-1]] += [i for i in range(FS, NLAY) if LT[i] == 'full_attention']
    SW = TC.sliding_window
    NH = TC.num_attention_heads
    PAD = TC.pad_token_id
    VID = model.config.video_token_id
    BOI = model.config.boi_token_id
    EOI = model.config.eoi_token_id
    CAPV = TC.final_logit_softcapping
    MINV = torch.finfo(torch.bfloat16).min
    LET = [tok.encode(c, add_special_tokens=False)[0] for c in 'ABCDE']
    PRE = tok.encode('<bos><|turn>user\n', add_special_tokens=False)
    SUF = '<turn|>\n<|turn>model\n'

    CAP = {'on': False, 'W': {}}
    def _hook(mod, inp, out):
        if CAP['on']:
            CAP['W'][mod.layer_idx] = out[1]
    for li in sorted(set(sum(READERS.values(), []))):
        LM.layers[li].self_attn.register_forward_hook(_hook)

    class GC:
        def __init__(s, reserve):
            s.bk = {}; s.bv = {}; s.n = {}; s.frozen = False; s.reserve = reserve
        def update(s, k, v, li, *a, **kw):
            Q = k.shape[2]; n = s.n.get(li, 0)
            if li not in s.bk or s.bk[li].shape[2] < n + Q:
                cap = max(n + Q + 256, (s.reserve if li in OWN_G else SW + 1024))
                nk = k.new_empty(k.shape[0], k.shape[1], cap, k.shape[3])
                nv = v.new_empty(v.shape[0], v.shape[1], cap, v.shape[3])
                if n:
                    nk[:, :, :n] = s.bk[li][:, :, :n]
                    nv[:, :, :n] = s.bv[li][:, :, :n]
                s.bk[li] = nk; s.bv[li] = nv
            s.bk[li][:, :, n:n + Q] = k
            s.bv[li][:, :, n:n + Q] = v
            if not s.frozen:
                s.n[li] = n + Q
            return s.bk[li][:, :, :n + Q], s.bv[li][:, :, :n + Q]
        def get_seq_length(s, *a, **kw):
            return 0
        @property
        def ns(s):
            return s.n.get(OWN_S[0], 0)
        @property
        def ng(s):
            return s.n.get(OWN_G[0], 0)
        def prune_sliding(s):
            for li in OWN_S:
                n = s.n[li]
                if n > SW:
                    s.bk[li][:, :, :SW] = s.bk[li][:, :, n - SW:n].clone()
                    s.bv[li][:, :, :SW] = s.bv[li][:, :, n - SW:n].clone()
                    s.n[li] = SW
        def gather(s, li, cols):
            n = s.n[li]; n2 = cols.shape[1]; ix = cols[None, :, :, None]
            K = torch.gather(s.bk[li][:, :, :n], 2, ix.expand(-1, -1, -1, s.bk[li].shape[-1]))
            V = torch.gather(s.bv[li][:, :, :n], 2, ix.expand(-1, -1, -1, s.bv[li].shape[-1]))
            s.bk[li][:, :, :n2] = K; s.bv[li][:, :, :n2] = V; s.n[li] = n2

    def fwd(ids, feats, a, C):
        ids_t = torch.tensor(ids, device=DEV)[None]; Q = ids_t.shape[1]; mm = ids_t == VID
        llm = ids_t.masked_fill(mm, PAD); e = EMB(llm); pli = LM.get_per_layer_inputs(llm, e)
        if feats is not None:
            e = e.masked_scatter(mm[..., None].expand_as(e), feats.to(e.dtype))
        pos = torch.arange(a, a + Q, device=DEV); Ts, Tg = C.ns, C.ng
        kp = torch.arange(a - Ts, a + Q, device=DEV)
        ok = (kp[None] <= pos[:, None]) & (pos[:, None] - kp[None] < SW)
        ms = torch.zeros(Q, Ts + Q, device=DEV, dtype=e.dtype).masked_fill(~ok, MINV)
        mg = torch.zeros(Q, Tg + Q, device=DEV, dtype=e.dtype)
        mg[:, Tg:] = torch.triu(torch.full((Q, Q), MINV, device=DEV, dtype=e.dtype), 1)
        out = LM(inputs_embeds=e, per_layer_inputs=pli,
                 attention_mask={'full_attention': mg[None, None], 'sliding_attention': ms[None, None]},
                 position_ids=pos[None], past_key_values=C, use_cache=True)
        return out.last_hidden_state

    def frame_ids(t, first, nper):
        s = f'{t // 60:02d}:{t % 60:02d} '
        return tok.encode(s if first else ' ' + s, add_special_tokens=False) + [BOI] + [VID] * nper + [EOI]

    def qtext(q, k):
        n = len(q['options'])
        o = [q['options'][(p + k) % n] for p in range(n)]
        return '\n' + q['question'] + '\n' + '\n'.join(f'{"ABCDE"[p]}. {o[p]}' for p in range(n)) + "\nAnswer with the option's letter from the given choices directly."

    def read(C, a, q, orders=None):
        n = len(q['options']); out = {}; C.frozen = True
        for k in (orders if orders is not None else range(min(n, 4))):
            h = fwd(tok.encode(qtext(q, k) + SUF, add_special_tokens=False), None, a, C)[0, -1]
            lg = model.lm_head(h).float()
            lg = torch.tanh(lg / CAPV) * CAPV if CAPV else lg
            out[k] = [round(float(x), 4) for x in lg[LET[:n]]]
        C.frozen = False
        return out

    def load(path, nF):
        vr0 = VideoReader(path, ctx=dcpu(0))
        h, w = vr0[0].shape[:2]; s = 360 / min(h, w)
        W_, H_ = int(round(w * s / 2) * 2), int(round(h * s / 2) * 2)
        fps = vr0.get_avg_fps(); n = len(vr0); del vr0
        vr = VideoReader(path, ctx=dcpu(0), width=W_, height=H_)
        nF = min(nF, int(n / fps))
        idx = [min(n - 1, int(round(t * fps))) for t in range(nF)]
        feats = []; first = None
        for i in range(0, nF, 32):
            fr = vr.get_batch(idx[i:i + 32]).asnumpy()
            md = VideoMetadata(total_num_frames=n, fps=fps, frames_indices=idx[i:i + 32], duration=n / fps, video_backend='decord')
            o = pr(text=['<|video|>'], videos=[list(fr)], video_metadata=[md], do_sample_frames=False, return_tensors='pt')
            f = base.get_video_features(o['pixel_values_videos'].to(DEV, torch.bfloat16), o['video_position_ids'].to(DEV), return_dict=True).pooler_output
            feats.append(f.reshape(len(fr), -1, f.shape[-1]))
            if first is None:
                first = (fr, idx[:32], n, fps)
        return torch.cat(feats), first

    def stream_rc(F, FID, rule, M, pos2id_t, pos2fr_t, skel_t):
        nF = len(FID); tot = sum(map(len, FID)) + len(PRE)
        C = GC(tot + 512 if rule == 'full' else min(tot, M) + 2048)
        fwd(PRE, None, 0, C); P = len(PRE); a = P
        E = lambda *sh, dt=torch.float32: torch.zeros(*sh, dtype=dt, device=DEV)
        NKV = C.bk[OWN_G[0]].shape[1]
        otok = [E(NKV, 0, dt=torch.long) for _ in OWN_G]
        oscr = [E(NKV, 0) for _ in OWN_G]
        ruse = [E(NKV, 0) for _ in OWN_G]
        rtok = E(0, dt=torch.long); rchk = E(0, dt=torch.long)
        nev = 0; g = torch.Generator(device=DEV); g.manual_seed(0)
        need_attn = rule not in ('full', 'rand')

        for k in range(nF):
            L = len(FID[k]); CAP['on'] = need_attn; CAP['W'] = {}
            fwd(FID[k], F[k], a, C); CAP['on'] = False; C.prune_sliding()
            if rule != 'full':
                nprev = len(rtok)
                rtok = torch.cat([rtok, torch.arange(a, a + L, device=DEV)])
                rchk = torch.cat([rchk, torch.full((L,), k, dtype=torch.long, device=DEV)])
                for j, li in enumerate(OWN_G):
                    ruse[j] = torch.cat([ruse[j], E(NKV, L)], 1)
                    if need_attn and nprev:
                        o = P + otok[j].shape[1]
                        for r in READERS[li]:
                            ruse[j][:, :nprev] += CAP['W'][r][0][:, :, o:o + nprev].float().reshape(NKV, NH // NKV, L, nprev).sum((1, 2))
                CAP['W'] = {}; nf = 0
                while True:
                    rc = rchk[nf:]
                    if len(rc) <= WN or int(rc[0]) == int(rc[-1]):
                        break
                    nf += int((rc == rc[0]).sum())
                if nf:
                    lv = rtok[:nf]; nrec = len(rtok) - nf; cap = max(0, M - P - nrec)
                    lv_ids = pos2id_t[lv]
                    sc_list = score_leaving_gemma(
                        rule, [ruse[j][:, :nf] for j in range(len(OWN_G))],
                        lv_ids, VID, BOI, EOI, rand_gen=g,
                    )
                    for j, li in enumerate(OWN_G):
                        assert C.n[li] == P + otok[j].shape[1] + len(rtok)
                        ctok = torch.cat([otok[j], lv[None].expand(NKV, -1)], 1)
                        cscr = torch.cat([oscr[j], sc_list[j]], 1)
                        nc = ctok.shape[1]
                        if nc > cap:
                            ki = select_store_gemma(rule, ctok, cscr, cap, pos2fr_t, skel_t, skel_frac=args.skel_frac)
                            nev += 1
                            ar = lambda x0, m: (x0 + torch.arange(m, device=DEV))[None].expand(NKV, -1)
                            C.gather(li, torch.cat([ar(0, P), P + ki, ar(P + nc, nrec)], 1))
                            otok[j] = ctok.gather(1, ki); oscr[j] = cscr.gather(1, ki)
                        else:
                            otok[j] = ctok; oscr[j] = cscr
                        ruse[j] = ruse[j][:, nf:]
                    rtok = rtok[nf:]; rchk = rchk[nf:]
            a += L

        diag = compute_store_diag(otok, OWN_G, pos2id_t, pos2fr_t, VID, BOI, EOI, nF) if rule != 'full' else {}
        return C, a, dict(n_evict=nev, kv_len=[C.n[li] for li in OWN_G], store=[int(o.shape[1]) for o in otok], positions=a, diag=diag)

    def run_checks(F, FID, q, pos2id_t, pos2fr_t, skel_t):
        m = min(NCHK, len(FID)); res = {}
        C_full, a_f, _ = stream_rc(F[:m], FID[:m], 'full', 0, pos2id_t, pos2fr_t, skel_t)
        mine = read(C_full, a_f, q, [0])[0]; del C_full
        C_unlim, a_u, _ = stream_rc(F[:m], FID[:m], 'ours', 10 ** 9, pos2id_t, pos2fr_t, skel_t)
        res['unlimited_eq_full'] = (read(C_unlim, a_u, q, [0])[0] == mine); del C_unlim
        # Verify strict same-budget parity across all selected rules at small M=2048
        lens = {}
        for rname in SEL:
            C_s, _, st_s = stream_rc(F[:m], FID[:m], rname, 2048, pos2id_t, pos2fr_t, skel_t)
            lens[rname] = st_s['kv_len']
            del C_s
        first_len = lens[SEL[0]]
        res['small_budget_kv_len'] = lens
        res['same_budget_all_rules'] = all(v == first_len and all(x <= 2048 for x in v) for v in lens.values())
        res['pass'] = bool(res['unlimited_eq_full'] and res['same_budget_all_rules'])
        return res

    QALL = [json.loads(l) for l in open(f'{B}/data/lvb_full_stream.jsonl' if args.bench == 'lvbench' else f'{B}/data/videomme/vmme_stream.jsonl')]
    VALL = json.load(open(f'{B}/data/qsel51.json'))['videos'] if args.bench == 'lvbench' and args.vset == 'sub20' else sorted({q['video_rel'] for q in QALL})
    need = {v: int(max(q['realtime'] for q in QALL if q['video_rel'] == v)) for v in VALL}

    if args.videos.strip():
        mine_v = [x.strip() for x in args.videos.split(',') if x.strip()]
    elif args.smoke > 0:
        mine_v = [sorted(VALL, key=lambda v: (need[v], v))[0]]
    else:
        order = sorted(VALL, key=lambda v: (-need[v], v))
        load_ = [0] * args.nparts; assign = [[] for _ in range(args.nparts)]
        for v in order:
            j = int(np.argmin(load_)); assign[j].append(v); load_[j] += need[v]
        mine_v = sorted(assign[args.part], key=lambda v: (need[v], v))
    if args.reverse:
        mine_v = list(reversed(mine_v))

    print(f'gemma_rc bench={args.bench} videos={len(mine_v)} M={args.M} streams={SEL} gpu={torch.cuda.get_device_name(0)}', flush=True)
    FIRST = [True]

    def one(v):
        qs = [q for q in QALL if q['video_rel'] == v]
        if args.smoke > 0:
            qs = qs[:args.smoke]
        t0 = time.time(); torch.cuda.reset_peak_memory_stats(); sec = {}; SM = {}
        nF = int(max(q['realtime'] for q in QALL if q['video_rel'] == v))
        if args.maxsec:
            nF = min(nF, args.maxsec)
        F, _first = load(qs[0]['video'], nF)
        nF = F.shape[0]; nper = F.shape[1]
        FID = [frame_ids(t, t == 0, nper) for t in range(nF)]
        pos2id_t, pos2fr_t, skel_t = build_gemma_skeleton_maps(FID, len(PRE), VID, BOI, EOI, k_vis=args.skel_kvis)
        pos2id_t = pos2id_t.to(DEV); pos2fr_t = pos2fr_t.to(DEV); skel_t = skel_t.to(DEV)
        sec['prep'] = round(time.time() - t0, 1)

        if FIRST[0]:
            SM = run_checks(F, FID, qs[0], pos2id_t, pos2fr_t, skel_t)
            print('CHECK', json.dumps(SM), flush=True)
            FIRST[0] = False
            if not SM['pass']:
                print('CHECK FAILED, stopping', flush=True)
                sys.exit(3)

        LG = {q['id']: {} for q in qs}; ST = {}
        C = GC(64); fwd(PRE, None, 0, C)
        for q in qs:
            for k, x in read(C, len(PRE), q).items():
                LG[q['id']][f'Q@o{k}'] = x
        del C

        ref_kv = None
        for name in SEL:
            t1 = time.time()
            C, a, st = stream_rc(F, FID, name, args.M, pos2id_t, pos2fr_t, skel_t)
            sec['stream_' + name] = round(time.time() - t1, 1)
            ST[name] = st
            if ref_kv is None:
                ref_kv = st['kv_len']
            assert st['kv_len'] == ref_kv and all(x <= args.M for x in st['kv_len']), f"Budget violation {name}: {st['kv_len']} vs {ref_kv}"
            for q in qs:
                for k, x in read(C, a, q).items():
                    LG[q['id']][f'{name}@o{k}'] = x
            del C; torch.cuda.empty_cache()

        rows = [dict(kind='q', id=q['id'], video=v, task=q['task'], track=q.get('track'), domain=q.get('domain'),
                     n=len(q['options']), gt=q['gt'], realtime=q['realtime'], lg=LG[q['id']]) for q in qs]
        right = {nm: sum(int(np.argmax(LG[q['id']][f'{nm}@o0'])) == q['gt'] for q in qs) for nm in ['Q'] + SEL}
        summ = dict(kind='v', video=v, nF=nF, nper=nper, tok_per_frame=len(FID[1]) if nF > 1 else len(FID[0]),
                    sec=sec, stats=ST, checks=SM, M=args.M, WN=WN, skel_frac=args.skel_frac, skel_kvis=args.skel_kvis,
                    gb_peak=round(torch.cuda.max_memory_allocated() / 1e9, 1),
                    gpu=torch.cuda.get_device_name(0), total=round(time.time() - t0, 1))
        tmp = f'{OD}/{v}.jsonl.tmp.{os.getpid()}'
        with open(tmp, 'w') as fo:
            for r in rows + [summ]:
                fo.write(json.dumps(r) + '\n')
        os.replace(tmp, f'{OD}/{v}.jsonl')
        print(f"[{time.strftime('%H:%M:%S')}] {v} nF={nF} q={len(qs)} tot={summ['total']}s kv={ref_kv[0]} right_o0={right}", flush=True)
        del F, pos2id_t, pos2fr_t, skel_t

    for v in mine_v:
        if os.path.exists(f'{OD}/{v}.jsonl'):
            continue
        lpath = os.path.join(args.lockdir, f'{v}.lock') if args.lockdir else ''
        if lpath:
            try:
                fd = os.open(lpath, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                os.write(fd, f"{os.getpid()} {time.time()}\n".encode())
                os.close(fd)
            except FileExistsError:
                continue
        try:
            gc.collect(); torch.cuda.empty_cache()
            one(v)
        except torch.OutOfMemoryError as e:
            with open(f'{OD}/{v}.oom', 'a') as fo:
                fo.write(json.dumps(dict(gpu=torch.cuda.get_device_name(0), err=str(e)[:200])) + '\n')
            print('OOM', v, flush=True)
        finally:
            if lpath:
                try:
                    os.remove(lpath)
                except OSError:
                    pass

    print('ALL_DONE_GEMMA_RC', flush=True)


if __name__ == '__main__':
    main()
