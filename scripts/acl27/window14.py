"""ovo-192. Same scoring and exit rules as ovo-162, only six requested arms."""

import torch
import numpy as np

POLICIES = ("base", "w2", "w16", "rank_settles", "halflife", "per_head")

TOKR = ("rank_settles", "halflife", "per_head")
AH = 16
GRACE = 2
WIN = {"w2": 2, "w16": 16}


def first_close_t(below, life, k):
    """an166.first_close in torch, per KV head. below (NKV, T, AH) bool for ages 1..AH; life (T,) ages logged at exit.
    Returns the number of counted ages per (head, token): the window closes before the first age index >= GRACE that starts a run
    of k ages that are below (ages past the token's life count as below); no such run -> its whole life.
    """
    A = below.shape[-1]
    ag = torch.arange(A, device=below.device)
    b = below | (ag[None, None] >= life[None, :, None])
    ok = torch.ones_like(b)
    for s_ in range(k):
        ok[:, :, : A - s_] &= b[:, :, s_:]
    ok[:, :, :GRACE] = False
    ok &= ag[None, None] < life[None, :, None]
    has = ok.any(-1)
    first = ok.int().argmax(-1)
    return torch.where(has, first, life[None].expand_as(first))


def tokwin(ret, A_, life, ch, EVj, k, nC, PHj):
    """per-token window lengths (NKV, T) for the T009b rules, from the attention logged at ages 1..AH while in the recent window.
    Definitions as in an166r.py (the T012 screen that chose them): halflife = 2 ages in a row below half the token's own peak so far;
    rank_settles = the token's percentile rank among the tokens of its own chunk (by score so far) moves < 0.05 for 2 ages in a row;
    per_head = fixed X per (layer, KV head) = median fade length (2 ages below the even share) of tokens arriving in the first 20%
    of the video, at least 3; tokens of the first 20% use their own fade length (X is not known yet when they leave).
    """
    ag = torch.arange(AH, device=A_.device)
    alive = (ag[None, None] < life[None, :, None]).float()
    Af = A_ * alive
    if ret == "halflife":
        return first_close_t(Af < 0.5 * torch.cummax(Af, -1).values, life, 2)
    if ret == "rank_settles":
        cum = Af.cumsum(-1)
        pct = torch.zeros_like(cum)
        for c_ in torch.unique(ch):
            m_ = (ch == c_).nonzero().squeeze(1)
            g_ = len(m_)
            rk = (
                cum[:, m_]
                .argsort(dim=1, stable=True)
                .argsort(dim=1, stable=True)
                .float()
            )  # rank by score so far, ties by position (as lexsort)
            pct[:, m_] = rk / max(g_ - 1, 1)
        settle = torch.zeros_like(cum, dtype=torch.bool)
        settle[:, :, 1:] = (pct[:, :, 1:] - pct[:, :, :-1]).abs() < 0.05
        return first_close_t(settle, life, 2)
    if ret == "per_head":
        evc = EVj[
            (ch[:, None] + ag[None] + 1).clamp(max=nC - 1)
        ]  # even share of the chunk at each age
        fade = first_close_t(torch.nan_to_num(A_ / evc[None], nan=0.0) < 1, life, 2)
        early = ch < 0.2 * nC
        if early.any():
            PHj["early"].append(fade[:, early].cpu())
        if PHj["X"] is None and (~early).any():
            e_ = (
                torch.cat(PHj["early"], 1).float().numpy()
                if PHj["early"]
                else fade.float().cpu().numpy()
            )
            PHj["X"] = torch.tensor(
                [max(int(np.median(e_[h])), GRACE + 1) for h in range(e_.shape[0])],
                device=A_.device,
            )
        out = fade.clone()
        if (~early).any():
            out[:, ~early] = torch.minimum(PHj["X"][:, None], life[None, ~early])
        return out
    raise ValueError(ret)


@torch.no_grad()
def sweep(ref, S, seed, VCc, policy):
    assert policy in POLICIES
    ret = "score" if policy == "base" else policy
    FULL, NL, WN, DEV = ref.FULL, len(ref.FULL), ref.WN, ref.DEV
    fwd, CAP, NKVH, att_, queries = ref.fwd, ref.CAP, ref.NKVH, ref.att_, ref.queries
    facl = ref.FACL
    nsched = [min(8192, b) for _, b in S["spans"]]
    nsec = [0] * len(nsched)
    exit_sum = exit_n = 0
    FACL_ = facl
    nstore = sum(1 for f in FACL_ if f > 0)
    torch.manual_seed(seed)
    nC = len(S["spans"])
    P = S["P"]
    cache = fwd(S, 0, P, None)
    NKV = cache.layers[FULL[0]].keys.shape[1]
    NKVH["n"] = NKV
    otok = [torch.zeros(NKV, 0, dtype=torch.long, device=DEV) for _ in FULL]
    oscr = [torch.zeros(NKV, 0, device=DEV) for _ in FULL]
    rtok = torch.zeros(0, dtype=torch.long, device=DEV)
    rchk = torch.zeros(0, dtype=torch.long, device=DEV)
    ruse = [torch.zeros(NKV, 0, device=DEV) for _ in FULL]
    st = dict(over_base_max=-(10**9), n_evict=0)
    vc = {f: 0 for f in set(FACL_) if f > 0}
    pchk = torch.full((S["spans"][-1][1],), -1, dtype=torch.long, device=DEV)
    for k_, (a_s, b_s) in enumerate(S["spans"]):
        pchk[a_s:b_s] = k_
    TR = (
        ret in TOKR
    )  # T009b rules: attention per age while in the recent window (read only by tokwin at exit)
    if TR:
        hist = [torch.zeros(NKV, 0, AH, device=DEV) for _ in FULL]
        EVt = [torch.zeros(nC, device=DEV) for _ in FULL]
        PH = [dict(early=[], X=None) for _ in FULL]
        st["win_sum"] = 0.0
        st["win_n"] = 0
        st["hist_maxrel"] = 0.0
    for k in range(nC):
        a, b = S["spans"][k]
        S["VC"][k] = VCc[k].to(DEV)
        CAP["on"] = True
        CAP["H"] = {}
        cache = fwd(S, a, b, cache, [k])
        CAP["on"] = False
        S["VC"].pop(k, None)
        L = b - a
        nprev = len(rtok)
        rtok = torch.cat([rtok, torch.arange(a, b, device=DEV)])
        rchk = torch.cat([rchk, torch.full((L,), k, dtype=torch.long, device=DEV)])
        mrec = torch.cat(
            [
                torch.ones(nprev, dtype=torch.bool, device=DEV),
                torch.zeros(L, dtype=torch.bool, device=DEV),
            ]
        )
        H = CAP["H"]
        for j, li in enumerate(FULL):
            ruse[j] = torch.cat([ruse[j], torch.zeros(NKV, L, device=DEV)], 1)
            if TR:
                hist[j] = torch.cat([hist[j], torch.zeros(NKV, L, AH, device=DEV)], 1)
            if FACL_[j] == 0:
                continue
            a_ = att_(queries(H, li, S["pos"][:, :, a:b], n=128), cache.layers[li].keys)
            if TR:
                EVt[j][k] = (
                    (a_.shape[0] // NKV) * a_.shape[1] / a_.shape[-1]
                )  # even share of this chunk, as m166 EV
            if nprev:
                o = P + otok[j].shape[1]
                ix = o + mrec.nonzero().squeeze(1)
                got = a_[:, :, ix].sum(1).view(NKV, -1, nprev).sum(1)
                if ret in WIN:
                    ruse[j][:, mrec] += (
                        got * ((k - rchk[:nprev]) <= WIN[ret]).float()[None]
                    )
                else:
                    ruse[j][:, mrec] += got
                if TR:
                    ag_ = k - rchk[:nprev]
                    okA = (ag_ >= 1) & (ag_ <= AH)
                    ii = okA.nonzero().squeeze(1)
                    hist[j][:, ii, ag_[ii] - 1] = got[:, ii]
            no_ = otok[j].shape[1]
            if no_ and ret in WIN:
                got = a_[:, :, P : P + no_].sum(1).view(NKV, -1, no_).sum(1)
                oscr[j] = oscr[j] + got * ((k - pchk[otok[j]]) <= WIN[ret]).float()
            del a_
        nf = 0
        while True:
            rc = rchk[nf:]
            rchunks = torch.unique(rc)
            if len(rc) <= WN or len(rchunks) <= 1:
                break
            kk = int(rchunks.min())
            nf += int((rc == kk).sum())
        lv = rtok[:nf]
        nrec = len(rtok) - nf
        base = max(0, nsched[k] - P - nrec)
        for f in vc:
            vc[f] = min(f * base, vc[f] + nf)
        ns = int(nsec[k])
        carve = (NL * ns + nstore - 1) // nstore
        tot = 0
        if nf:
            life = k - rchk[:nf]
            assert int(life.max()) <= AH
            exit_sum += int(life.sum())
            exit_n += nf
        if TR and nf:
            newsc = []
            life_ = (k - rchk[:nf]).clamp(max=AH)
            for j in range(NL):
                if FACL_[j] == 0:
                    newsc.append(ruse[j][:, :nf])
                    continue
                A_ = hist[j][:, :nf]
                ln_ = tokwin(ret, A_, life_, rchk[:nf], EVt[j], k, nC, PH[j])
                cum = (
                    A_
                    * (
                        torch.arange(AH, device=DEV)[None, None] < life_[None, :, None]
                    ).float()
                ).cumsum(-1)
                newsc.append(
                    cum.gather(-1, (ln_ - 1).clamp(min=0)[..., None]).squeeze(-1)
                    * (ln_ > 0).float()
                )
                full_ = cum.gather(
                    -1, (life_ - 1).clamp(min=0)[None, :, None].expand(NKV, -1, 1)
                ).squeeze(
                    -1
                )  # whole life = base score
                st["hist_maxrel"] = max(
                    st["hist_maxrel"],
                    float(
                        (
                            (full_ - ruse[j][:, :nf]).abs()
                            / ruse[j][:, :nf].abs().clamp_min(1e-12)
                        ).max()
                    ),
                )
                st["win_sum"] += float(ln_.float().sum())
                st["win_n"] += ln_.numel()
        else:
            newsc = [ruse[j][:, :nf] for j in range(NL)]
        if TR:
            hist = [h_[:, nf:] for h_ in hist]
        for j, li in enumerate(FULL):
            Lr = cache.layers[li]
            no = otok[j].shape[1]
            N_ = Lr.keys.shape[2]
            assert N_ == P + no + len(rtok)
            r0 = P + no
            ctok = torch.cat([otok[j], lv[None].expand(NKV, -1)], 1)
            ccol = torch.cat(
                [
                    P + torch.arange(no, device=DEV)[None].expand(NKV, -1),
                    (r0 + torch.arange(nf, device=DEV))[None].expand(NKV, -1),
                ],
                1,
            )
            cscr = torch.cat([oscr[j], newsc[j]], 1)
            f = FACL_[j]
            capj = 0 if f == 0 else max(0, min(f * base, vc[f]) - carve)
            nc_ = ctok.shape[1]
            if nc_ > capj:
                if f:
                    st["n_evict"] += 1
                ki = (
                    cscr.topk(capj, dim=1).indices
                    if capj
                    else torch.zeros(NKV, 0, dtype=torch.long, device=DEV)
                )
            else:
                ki = torch.arange(nc_, device=DEV)[None].expand(NKV, -1)
            ki = ki.gather(1, ctok.gather(1, ki).argsort(1))
            cols = torch.cat(
                [
                    torch.arange(P, device=DEV)[None].expand(NKV, -1),
                    ccol.gather(1, ki),
                    (r0 + nf + torch.arange(nrec, device=DEV))[None].expand(NKV, -1),
                ],
                1,
            )
            if cols.shape[1] != N_ or not bool(
                (cols == torch.arange(N_, device=DEV)[None]).all()
            ):
                ix = cols[None, :, :, None]
                Lr.keys = torch.gather(
                    Lr.keys, 2, ix.expand(-1, -1, -1, Lr.keys.shape[-1])
                )
                Lr.values = torch.gather(
                    Lr.values, 2, ix.expand(-1, -1, -1, Lr.values.shape[-1])
                )
            otok[j] = ctok.gather(1, ki)
            oscr[j] = cscr.gather(1, ki)
            ruse[j] = ruse[j][:, nf:]
            tot += Lr.keys.shape[2]
        rtok = rtok[nf:]
        rchk = rchk[nf:]
        btot = sum(
            P + len(rtok) + (min(f * base, vc[f]) if f > 0 else 0) for f in FACL_
        )
        tot += NL * ns
        assert tot <= btot, ("budget", k, tot, btot)
        st["over_base_max"] = max(st["over_base_max"], tot - btot)
    for j in range(NL):
        assert bool((otok[j][:, 1:] > otok[j][:, :-1]).all())
    lay = [dict(P=P, old=int(otok[j].shape[1]), rec=len(rtok)) for j in range(NL)]
    st.update(exit_sum=exit_sum, exit_n=exit_n)
    if ret == "per_head":
        st["calibrated"] = [x["X"].tolist() for j, x in enumerate(PH) if FACL_[j]]
    return (
        cache,
        lay,
        st,
        torch.stack([x for j, x in enumerate(otok) if FACL_[j]]).cpu().numpy(),
    )
