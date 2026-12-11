"""Optional subject bonus stacked on the later-use score. Does not replace u_j.

Paper Later-Use (store) is retention mode ``score`` (the default): the score of an
entry leaving the recent window is the frozen later-use sum u_j, unchanged.
Mode ``subject`` keeps that sum and adds a bonus for visual tokens of a main subject:

    s_j = u_j + alpha * mu_h * m_j

m_j is 1 when token j belongs to a main subject and 0 otherwise (background,
non-visual tokens, or an entity not yet seen in ``min_hits`` chunks). mu_h is the
mean of max(u, 0) over the tokens leaving the window on KV head h. alpha defaults
to 0.5. alpha 0, or a membership vector that is all zero, returns the same tensor
u_j, so the paper ranking is unchanged.

A main subject is a compact region of visual tokens that is distinctive from the
rest of its chunk and that reappears across chunks (matched by cosine similarity
of the region's feature). At most ``max_subjects`` such tracks are main. This is
an appearance tracker on the stream's own visual tokens, not a trained detector,
and it does not read or write segment tokens. Segment entries stay an optional
add-on of the caller (the same-budget comparison passes nsec = 0).

``patch_stream_source`` turns ``m100lib.stream100`` into the same loop with two
hooks: an optional per-chunk observe, and ``RETSC`` for the leaving-token score.
Mode ``score`` makes ``RETSC`` return u_j.
"""
import os
import torch

DEFAULT_ALPHA = 0.5
RETS = {'mode': 'score', 'alpha': DEFAULT_ALPHA, 'tracker': None, 'observe': None, '_lv': None, '_m': None}


def merged_thw(grid_thw, n_tok, spatial_merge=2):
    """(t, h, w) of the visual tokens. Qwen-VL's grid is pre-merge; the LLM sees the spatially merged grid.

    Tries (t, h/merge, w/merge), then the raw grid, then a temporal merge as well. The first candidate
    whose product equals n_tok wins. Token order is that grid flattened time-major, then row-major.
    """
    t, h, w = (int(grid_thw[0]), int(grid_thw[1]), int(grid_thw[2]))
    ms = int(spatial_merge)
    cands = []
    if ms >= 1 and h % ms == 0 and w % ms == 0:
        cands.append((t, h // ms, w // ms))
    cands.append((t, h, w))
    if ms > 1 and t % ms == 0 and h % ms == 0 and w % ms == 0:
        cands.append((t // ms, h // ms, w // ms))
    seen = set()
    for c in cands:
        if c in seen or min(c) < 1:
            continue
        seen.add(c)
        if c[0] * c[1] * c[2] == int(n_tok):
            return c
    raise ValueError(f'cannot map {int(n_tok)} visual tokens onto grid {(t, h, w)} with spatial merge {ms}')


def _l2(x, dim=-1):
    return x / x.norm(dim=dim, keepdim=True).clamp_min(1e-8)


def _components(mask):
    """4-connected components of a bool (h, w) mask, largest first. Each component is a list of (y, x)."""
    h, w = mask.shape
    seen = torch.zeros_like(mask, dtype=torch.bool)
    comps = []
    ys, xs = torch.where(mask)
    for y0, x0 in zip(ys.tolist(), xs.tolist()):
        if bool(seen[y0, x0]):
            continue
        stack = [(y0, x0)]
        seen[y0, x0] = True
        cells = []
        while stack:
            y, x = stack.pop()
            cells.append((y, x))
            for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)):
                y2, x2 = y + dy, x + dx
                if 0 <= y2 < h and 0 <= x2 < w and bool(mask[y2, x2]) and not bool(seen[y2, x2]):
                    seen[y2, x2] = True
                    stack.append((y2, x2))
        comps.append(cells)
    comps.sort(key=len, reverse=True)
    return comps


def chunk_saliency(feat, thw):
    """Per-cell salience of one chunk. feat is (t*h*w, D) in (t, h, w) order.

    Salience is how unlike a cell is from the other cells (center-surround). With two or more
    frames it is averaged with how much the cell changes between consecutive frames.
    Returns (sal (h, w), spatial (h, w, D) averaged over time).
    """
    t, h, w = thw
    if feat.ndim != 2 or feat.shape[0] != t * h * w:
        raise ValueError((tuple(feat.shape), thw))
    x = torch.nan_to_num(feat.float().reshape(t, h, w, -1), nan=0.0, posinf=0.0, neginf=0.0)
    spatial = x.mean(0)
    flat = _l2(spatial.reshape(-1, spatial.shape[-1]))
    others = flat.sum(0) - flat
    sal = (1.0 - (flat * _l2(others)).sum(-1)).reshape(h, w)
    if t >= 2:
        a = _l2(x[:-1])
        b = _l2(x[1:])
        motion = (1.0 - (a * b).sum(-1)).mean(0)
        sal = 0.5 * (sal / sal.amax().clamp_min(1e-8)) + 0.5 * (motion / motion.amax().clamp_min(1e-8))
    return sal, spatial


def _proto(spatial, cells):
    v = torch.stack([spatial[y, x] for y, x in cells]).mean(0)
    n = v.norm()
    if float(n) < 1e-8:
        return None
    return v / n


class SubjectTracker:
    """Online tracks of compact, distinctive visual regions. A track is a main subject after ``min_hits`` chunks.

    ``observe(positions, feat, thw)`` records which absolute token positions belong to which track.
    ``membership(positions)`` is 1 for positions whose track is currently main. Confirmation is read at
    query time, so a token still in the recent window picks up the bonus once its subject has reappeared,
    including tokens that left the chunk before the second sighting but have not yet been scored.
    """

    def __init__(self, match_cos=0.70, min_hits=2, max_subjects=4, max_proto=16, ema=0.3, min_cells=3, sal_z=0.5, max_frac=0.45, bg_cos=0.92):
        self.match_cos = float(match_cos)
        self.min_hits = int(min_hits)
        self.max_subjects = int(max_subjects)
        self.max_proto = int(max_proto)
        self.ema = float(ema)
        self.min_cells = int(min_cells)
        self.sal_z = float(sal_z)
        self.max_frac = float(max_frac)
        self.bg_cos = float(bg_cos)
        self.protos = []
        self.next_id = 0
        self.assign = None
        self.chunk = -1

    def _ensure(self, n):
        if n <= 0:
            return
        if self.assign is None:
            self.assign = torch.full((n,), -1, dtype=torch.int64)
        elif self.assign.shape[0] < n:
            g = torch.full((n,), -1, dtype=torch.int64)
            g[:self.assign.shape[0]] = self.assign
            self.assign = g

    def main_ids(self):
        cand = [p for p in self.protos if p['hits'] >= self.min_hits]
        cand.sort(key=lambda p: (-p['hits'], -p['support'], -p['last'], -p['id']))
        return {p['id'] for p in cand[:self.max_subjects]}

    def _evict_if_needed(self):
        if len(self.protos) < self.max_proto:
            return
        mains = self.main_ids()

        def key(p):
            return (p['id'] in mains, p['hits'], p['last'], p['support'])

        self.protos.remove(min(self.protos, key=key))

    def _update(self, p, vec, ncells):
        v = (1.0 - self.ema) * p['vec'] + self.ema * vec
        p['vec'] = v / v.norm().clamp_min(1e-8)
        p['hits'] += 1
        p['support'] += int(ncells)
        p['last'] = self.chunk

    def _match(self, locals_):
        """locals_: list of (unit proto, cells). Returns a global id per local entity."""
        assign = [-1] * len(locals_)
        if not locals_:
            return assign
        used_b, used_l = set(), set()
        if self.protos:
            bank = torch.stack([p['vec'] for p in self.protos])
            loc = torch.stack([v for v, _ in locals_])
            if bank.shape[-1] != loc.shape[-1]:
                raise ValueError(f'subject feature dim changed from {bank.shape[-1]} to {loc.shape[-1]}')
            sim = loc @ bank.T
            pairs = sorted(((float(sim[i, j]), i, j) for i in range(sim.shape[0]) for j in range(sim.shape[1])), reverse=True)
            for s, i, j in pairs:
                if s < self.match_cos or i in used_l or j in used_b:
                    continue
                used_l.add(i)
                used_b.add(j)
                assign[i] = self.protos[j]['id']
                self._update(self.protos[j], locals_[i][0], len(locals_[i][1]))
        for i, (vec, cells) in enumerate(locals_):
            if assign[i] != -1:
                continue
            self._evict_if_needed()
            pid = self.next_id
            self.next_id += 1
            self.protos.append(dict(id=pid, vec=vec.detach().clone(), hits=1, support=len(cells), last=self.chunk))
            assign[i] = pid
        return assign

    def _entities(self, feat, thw):
        t, h, w = thw
        sal, spatial = chunk_saliency(feat, thw)
        mu, sd = sal.mean(), sal.std(correction=0)
        if float(sd) == 0.0:
            return torch.full((t * h * w,), -1, dtype=torch.int64)
        mask = sal > (mu + self.sal_z * sd)
        frame = _l2(spatial.reshape(-1, spatial.shape[-1]).mean(0))
        area_cap = max(self.min_cells, int(self.max_frac * h * w))
        locals_ = []
        for cells in _components(mask):
            if len(cells) < self.min_cells or len(cells) > area_cap:
                continue
            v = _proto(spatial, cells)
            if v is None or float(v @ frame) > self.bg_cos:
                continue
            locals_.append((v, cells))
        gids = self._match(locals_)
        grid = torch.full((h, w), -1, dtype=torch.int64)
        for gid, (_, cells) in zip(gids, locals_):
            for y, x in cells:
                grid[y, x] = gid
        return grid.reshape(-1).repeat(t)

    def observe(self, positions, feat, thw):
        positions = positions.detach().cpu().long().view(-1)
        feat = feat.detach().float().cpu()
        t, h, w = (int(thw[0]), int(thw[1]), int(thw[2]))
        if min(t, h, w) < 1 or t * h * w != feat.shape[0] or feat.shape[0] != positions.numel() or feat.ndim != 2:
            raise ValueError((tuple(positions.shape), tuple(feat.shape), (t, h, w)))
        self.chunk += 1
        if positions.numel() == 0:
            return
        ids = self._entities(feat, (t, h, w))
        self._ensure(int(positions.max()) + 1)
        self.assign[positions] = ids

    def membership(self, positions):
        pos = positions.detach().cpu().long().view(-1)
        out = torch.zeros(pos.numel(), dtype=torch.float32)
        if pos.numel() == 0 or self.assign is None:
            return out
        mains = self.main_ids()
        if not mains:
            return out
        n = self.assign.shape[0]
        ok = (pos >= 0) & (pos < n)
        if not bool(ok.any()):
            return out
        ids = torch.full((pos.numel(),), -1, dtype=torch.int64)
        ids[ok] = self.assign[pos[ok]]
        return torch.isin(ids, torch.tensor(sorted(mains), dtype=torch.int64)).to(torch.float32)

    def stats(self):
        n_as = int((self.assign >= 0).sum()) if self.assign is not None else 0
        n_mem = int(self.membership(torch.arange(self.assign.shape[0])).sum()) if self.assign is not None else 0
        return dict(n_proto=len(self.protos), n_main=len(self.main_ids()), n_assigned=n_as, n_member=n_mem, main_ids=sorted(self.main_ids()))


def stack_subject_bonus(u, member, alpha=DEFAULT_ALPHA):
    """s = u + alpha * mu * m, with mu the per-head mean of max(u, 0). Same tensor as u when the bonus is identically zero."""
    if u.ndim != 2:
        raise ValueError(tuple(u.shape))
    if member.ndim != 1 or member.shape[0] != u.shape[1]:
        raise ValueError((tuple(member.shape), tuple(u.shape)))
    if u.numel() == 0 or float(alpha) == 0.0:
        return u
    m = member.to(device=u.device, dtype=u.dtype).reshape(1, -1)
    if not bool(torch.any(m != 0)):
        return u
    mu = u.detach().clamp_min(0).mean(dim=1, keepdim=True)
    if float(mu.abs().sum()) == 0.0:
        return u
    return u + (float(alpha) * mu) * m


def RETSC(ru, lv, NKV):
    """Score of the tokens leaving the recent window. ``score`` returns u_j (ru) unchanged.

    ``recent`` is the token position (keeps the newest). ``rand`` is a uniform draw, one per head.
    ``subject`` is u_j plus the subject bonus. NKV is the head count of ru.
    """
    mode = RETS['mode']
    if mode == 'recent':
        return lv[None].expand(NKV, -1).float()
    if mode == 'rand':
        return torch.rand(NKV, len(lv), device=ru.device, dtype=ru.dtype)
    if mode == 'score':
        return ru
    if mode == 'subject':
        if float(RETS['alpha']) == 0.0 or ru.numel() == 0:
            return ru
        tr = RETS.get('tracker')
        if tr is None:
            raise RuntimeError("retention mode 'subject' needs RETS['tracker']")
        if RETS.get('_lv') is not lv:
            RETS['_lv'] = lv
            RETS['_m'] = tr.membership(lv)
        return stack_subject_bonus(ru, RETS['_m'], RETS['alpha'])
    raise ValueError(f'unknown retention mode {mode!r} (expected score, rand, recent, subject)')


def make_observe(ids, VCc, grid, vtok, tracker, spatial_merge=2):
    """observe(k, a, b) for the stream patch: visual tokens of chunk k, in absolute positions, go into ``tracker``."""

    def observe(k, a, b):
        sl = ids[a:b]
        m = sl == vtok
        if not bool(m.any()):
            return
        mc = m.detach().cpu()
        feat = VCc[k].detach().float().cpu()
        pos = torch.arange(a, b)[mc]
        if feat.shape[0] != pos.numel():
            raise RuntimeError(f'chunk {k}: {feat.shape[0]} visual features vs {int(pos.numel())} video tokens')
        g = grid[k]
        thw = merged_thw(g.tolist() if hasattr(g, 'tolist') else g, int(pos.numel()), spatial_merge)
        tracker.observe(pos, feat, thw)

    return observe


def patch_stream_source(src):
    """stream100 source -> stream157. Same loop. Optional observe after each chunk; leaving score goes through RETSC.

    Fails if the two anchors in stream100 have moved, so a paper-path edit cannot be patched silently.
    """
    old_pop = "S['VC'].pop(k, None); L = b - a"
    old_cscr = 'cscr = torch.cat([oscr[j], ruse[j][:, :nf]], 1)'
    if src.count(old_pop) != 1 or src.count(old_cscr) != 1 or src.count('def stream100') != 1:
        raise RuntimeError('stream100 anchors moved; subject patch was not applied')
    src = src.replace('def stream100', 'def stream157', 1)
    src = src.replace(old_pop, old_pop + "\n        if RETS.get('observe'): RETS['observe'](k, a, b)", 1)
    src = src.replace(old_cscr, 'cscr = torch.cat([oscr[j], RETSC(ruse[j][:, :nf], lv, NKV)], 1)', 1)
    if "RETS.get('observe')" not in src or 'RETSC(' not in src or 'ruse[j][:, :nf]], 1)' in src:
        raise RuntimeError('subject patch incomplete')
    return src


def retain_indices(u, member, cap, alpha=DEFAULT_ALPHA):
    """Per-head top-``cap`` under the stacked score. The cap is the memory budget; the bonus only changes the order."""
    s = stack_subject_bonus(u, member, alpha)
    if cap <= 0 or u.shape[1] == 0:
        return torch.zeros(u.shape[0], 0, dtype=torch.long), s
    k = min(int(cap), u.shape[1])
    return s.topk(k, dim=1).indices, s


def _basis(d, i):
    e = torch.zeros(d)
    e[i] = 1.0
    return e


def _scene(h, w, blocks, d, noise, gen, t=1):
    """blocks: list of (y0, y1, x0, x1, basis index). Background is basis 0. Returns (t*h*w, d)."""
    frame = _basis(d, 0).view(1, 1, d).expand(h, w, d).contiguous()
    for y0, y1, x0, x1, bi in blocks:
        frame[y0:y1, x0:x1] = _basis(d, bi)
    frames = []
    for _ in range(t):
        frames.append(frame + noise * torch.randn(h, w, d, generator=gen))
    return torch.stack(frames, 0).reshape(t * h * w, d)


def _stream100_source():
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'm100lib.py')
    text = open(path).read()
    start = text.index('def stream100(')
    end = text.index('\nclass Proj100')
    return text[start:end]


def _fake_stream_check(cases, check):
    """Run the real stream100 loop, patched, on a tiny CPU cache. No model and no dataset.

    Mode ``score``, and mode ``subject`` with alpha 0 (observe still runs), must match the unpatched
    loop bitwise. A large subject bonus must change which entries are kept, under the same budget.
    """
    import math
    src = _stream100_source()
    P, L, nC = 4, 8, 6
    NKV, D, DHEAD = 2, 4, 4
    total = P + L * nC
    spans = [(P + i * L, P + (i + 1) * L) for i in range(nC)]

    class _Layer:
        def __init__(self, seq):
            self.keys = torch.zeros(1, NKV, seq, D)
            self.values = torch.zeros(1, NKV, seq, D)

    class _Cache:
        def __init__(self, seq):
            self.layers = [_Layer(seq), _Layer(seq)]

    def fwd(S, a, b, cache, ks=()):
        add = b - a
        if cache is None:
            cache = _Cache(add)
            for lay in cache.layers:
                lay.keys = torch.randn(1, NKV, add, D)
                lay.values = torch.randn(1, NKV, add, D)
            return cache
        for lay in cache.layers:
            lay.keys = torch.cat([lay.keys, torch.randn(1, NKV, add, D)], 2)
            lay.values = torch.cat([lay.values, torch.randn(1, NKV, add, D)], 2)
        return cache

    def queries(H, li, pos, n=128):
        return torch.zeros(1, NKV, min(n, pos.shape[-1]), DHEAD)

    def att_(qv, K):
        n = K.shape[2]
        return torch.full((qv.shape[1], qv.shape[2], n), 1.0 / n)

    def build_S():
        return dict(spans=spans, P=P, pos=torch.zeros(3, 1, total), VC={})

    VCc = {k: torch.zeros(L, D) for k in range(nC)}
    nsched = [14] * nC
    nsec = [0] * nC
    base_ns = dict(torch=torch, math=math, fwd=fwd, queries=queries, att_=att_, FULL=[0, 1], NL=2, DEV='cpu', WN=10, CAP={'on': False, 'H': {}}, NKVH={'n': None})

    def run(fn, ns, seed=0, facl=(2, 0)):
        torch.manual_seed(seed)
        return fn(build_S(), seed, VCc, nsched, nsec, facl=list(facl))

    ns0 = dict(base_ns)
    exec(src, ns0)
    ref, lay_ref, st_ref = run(ns0['stream100'], ns0)
    check('fake stream budget holds', st_ref['over_base_max'] <= 0, st_ref['over_base_max'])
    check('fake stream keeps a partial store', 0 < lay_ref[0]['old'] < nC * L, lay_ref[0]['old'])

    patched = patch_stream_source(src)
    ns1 = dict(base_ns)
    ns1['RETS'] = RETS
    ns1['RETSC'] = RETSC
    exec(patched, ns1)
    saved = dict(RETS)
    try:
        RETS.clear()
        RETS.update(mode='score', alpha=DEFAULT_ALPHA, tracker=None, observe=None, _lv=None, _m=None)
        c_score, lay_score, st_score = run(ns1['stream157'], ns1)
        check('mode score matches stream100 keys', all(torch.equal(c_score.layers[i].keys, ref.layers[i].keys) and torch.equal(c_score.layers[i].values, ref.layers[i].values) for i in (0, 1)))
        check('mode score matches stream100 store size', [d['old'] for d in lay_score] == [d['old'] for d in lay_ref])

        tr = SubjectTracker()
        tr.protos.append(dict(id=1, vec=torch.ones(D), hits=tr.min_hits, support=4, last=0))
        tr.next_id = 2

        def observe(k, a, b):
            pos = torch.arange(a, b)
            tr._ensure(b)
            ids = torch.full((b - a,), -1, dtype=torch.int64)
            ids[(pos % 2) == 0] = 1
            tr.assign[pos] = ids

        RETS.update(mode='subject', alpha=0.0, tracker=tr, observe=observe, _lv=None, _m=None)
        c0, lay0, st0 = run(ns1['stream157'], ns1)
        check('subject alpha 0 matches stream100 keys', all(torch.equal(c0.layers[i].keys, ref.layers[i].keys) and torch.equal(c0.layers[i].values, ref.layers[i].values) for i in (0, 1)))
        check('subject alpha 0 budget', st0['over_base_max'] <= 0 and [d['old'] for d in lay0] == [d['old'] for d in lay_ref])
        check('observe ran during alpha 0', tr.assign is not None and int((tr.assign == 1).sum()) > 0)

        RETS.update(mode='subject', alpha=1000.0, tracker=tr, observe=observe, _lv=None, _m=None)
        c1, lay1, st1 = run(ns1['stream157'], ns1)
        check('subject bonus keeps the same store size', [d['old'] for d in lay1] == [d['old'] for d in lay_ref])
        check('subject bonus stays inside the budget', st1['over_base_max'] <= 0)
        check('subject bonus changes which entries are kept', not torch.equal(c1.layers[0].keys, ref.layers[0].keys))
        check('subject bonus keeps finite keys', bool(torch.isfinite(c1.layers[0].keys).all()))

        sizes = []
        for mode in ('score', 'rand', 'recent', 'subject'):
            RETS.update(mode=mode, alpha=DEFAULT_ALPHA, tracker=tr, observe=observe if mode == 'subject' else None, _lv=None, _m=None)
            _, lay_m, st_m = run(ns1['stream157'], ns1, seed=1)
            check(f'{mode} budget', st_m['over_base_max'] <= 0)
            sizes.append([d['old'] for d in lay_m])
        check('same budget across score, rand, recent, subject', all(s == sizes[0] for s in sizes), sizes)
    finally:
        RETS.clear()
        RETS.update(saved)


def self_check():
    """Case checks that do not need a GPU, a checkpoint, or a dataset. Raises on the first failure."""
    cases = []

    def check(name, cond, detail=None):
        if not cond:
            raise AssertionError(name if detail is None else f'{name}: {detail}')
        cases.append(name)

    check('merged grid prefers spatial merge', merged_thw((1, 16, 16), 64, 2) == (1, 8, 8))
    check('merged grid keeps raw grid when that is the token count', merged_thw((2, 4, 4), 32, 2) == (2, 4, 4))
    check('merged grid two frames', merged_thw((2, 8, 8), 32, 2) == (2, 4, 4))
    try:
        merged_thw((1, 3, 5), 7, 2)
        check('merged grid rejects a bad count', False)
    except ValueError:
        check('merged grid rejects a bad count', True)
    check('paper mode is the default', RETS['mode'] == 'score' and RETS['observe'] is None)
    here = os.path.dirname(os.path.abspath(__file__))
    m157 = open(os.path.join(here, 'm157.py')).read()
    for needle in ("('base', 'score')", "('Brand', 'rand')", "('Brec', 'recent')", "('Bsub', 'subject')", 'nsec = [0] * nC', 'patch_stream_source', 'score_eq_stream100', 'subject_alpha0_eq_stream100', 'same_store_size'):
        check(f'm157 keeps {needle}', needle in m157)
    check('m157 does not turn segments on', 'nsec = [1]' not in m157 and 'load_proj' not in m157)
    src = _stream100_source()
    check('stream100 still exposes the two patch anchors', "S['VC'].pop(k, None); L = b - a" in src and 'cscr = torch.cat([oscr[j], ruse[j][:, :nf]], 1)' in src)
    patched = patch_stream_source(src)
    check('patch keeps a single observe hook and routes the leaving score through RETSC', patched.count("RETS.get('observe')") == 1 and patched.count('RETSC(') == 1)
    check('patch no longer writes the raw later-use row straight into cscr', 'ruse[j][:, :nf]], 1)' not in patched)

    g = torch.Generator().manual_seed(0)
    H = W = D = 8
    bg = _scene(H, W, [], D, 0.02, g, t=4)
    tr = SubjectTracker()
    for c in range(4):
        tr.observe(torch.arange(c * 100, c * 100 + H * W), bg[c * H * W:(c + 1) * H * W], (1, H, W))
    check('uniform frames create no main subject', tr.stats()['n_main'] == 0 and tr.stats()['n_member'] == 0, tr.stats())

    def block_positions(c, y0, y1, x0, x1, base=1000):
        pos = []
        for y in range(y0, y1):
            for x in range(x0, x1):
                pos.append(base + c * 100 + y * W + x)
        return pos

    tr = SubjectTracker()
    mem_after = []
    for c in range(4):
        feat = _scene(H, W, [(2, 5, 2, 5, 1)], D, 0.02, g)
        pos = torch.arange(1000 + c * 100, 1000 + c * 100 + H * W)
        tr.observe(pos, feat, (1, H, W))
        mem_after.append(int(tr.membership(torch.tensor(block_positions(c, 2, 5, 2, 5))).sum()))
    check('a subject is not main on its first sighting', mem_after[0] == 0, mem_after)
    check('a persistent 3x3 subject is kept after the second sighting', mem_after[1:] == [9, 9, 9], mem_after)
    bg_pos = [1000 + 3 * 100 + y * W + x for y in range(H) for x in range(W) if not (2 <= y < 5 and 2 <= x < 5)]
    check('background tokens of that chunk get no bonus', int(tr.membership(torch.tensor(bg_pos)).sum()) == 0)
    check('unobserved positions get no bonus', float(tr.membership(torch.tensor([3, 9000])).sum()) == 0.0)

    tr = SubjectTracker()
    for c in range(4):
        blocks = [(1, 4, 1, 4, 1)] + ([(1, 4, 5, 8, 2)] if c == 0 else [])
        tr.observe(torch.arange(c * 200, c * 200 + H * W), _scene(H, W, blocks, D, 0.02, g), (1, H, W))
    check('a one-off distractor never becomes main', int(tr.membership(torch.tensor([y * W + x + 5 for y in range(1, 4) for x in range(0, 3)])).sum()) == 0)
    check('the persistent subject still does', int(tr.membership(torch.tensor([y * W + x for y in range(1, 4) for x in range(1, 4)])).sum()) == 9)

    tr = SubjectTracker()
    for c in range(2):
        feat = _scene(H, W, [(0, 3, 0, 3, 1), (5, 8, 5, 8, 2)], D, 0.02, g)
        tr.observe(torch.arange(c * 300, c * 300 + H * W), feat, (1, H, W))
    check('two persistent subjects both stay main', tr.stats()['n_main'] == 2, tr.stats())
    ids = tr.assign[300:300 + H * W].unique().tolist()
    check('two subjects in one chunk do not share a track', len([i for i in ids if i >= 0]) == 2, ids)

    tr = SubjectTracker()
    for c, present in enumerate((True, False, True)):
        feat = _scene(H, W, [(2, 5, 2, 5, 1)] if present else [], D, 0.0, g)
        tr.observe(torch.arange(c * 400, c * 400 + H * W), feat, (1, H, W))
    back = [2 * 400 + y * W + x for y in range(2, 5) for x in range(2, 5)]
    gap = [1 * 400 + y * W + x for y in range(2, 5) for x in range(2, 5)]
    check('a subject that reappears after a gap keeps one track', tr.stats()['n_main'] == 1 and tr.stats()['n_proto'] == 1, tr.stats())
    check('the sightings are marked and the gap is not', int(tr.membership(torch.tensor(back)).sum()) == 9 and int(tr.membership(torch.tensor(gap)).sum()) == 0)

    # t = 2: the subject is invisible in the time average of appearance only if we failed to mix motion.
    # Frame content is built per-token below: background e0, and the second frame's 3x3 switches to e1.
    tr = SubjectTracker()
    for c in range(2):
        f0 = _basis(D, 0).view(1, 1, D).expand(H, W, D).contiguous()
        f1 = f0.clone()
        f1[2:5, 2:5] = _basis(D, 1)
        feat = torch.stack([f0, f1], 0).reshape(2 * H * W, D)
        tr.observe(torch.arange(c * 500, c * 500 + 2 * H * W), feat, (2, H, W))
    sub = [y * W + x for y in range(2, 5) for x in range(2, 5)]
    mem = tr.membership(torch.tensor([500 + i for i in sub] + [500 + H * W + i for i in sub]))
    check('both frames of a moving subject are marked', int(mem.sum()) == 18, int(mem.sum()))
    check('static background cells are not', int(tr.membership(torch.tensor([500 + y * W + x for y in range(H) for x in range(W) if (y, x) not in {(a, b) for a in range(2, 5) for b in range(2, 5)}])).sum()) == 0)

    tr = SubjectTracker(max_subjects=4)
    boxes = [(0, 4, 0, 4, 1), (0, 3, 6, 9, 2), (0, 3, 12, 15, 3), (6, 8, 0, 3, 4), (6, 8, 6, 8, 5)]
    HH = WW = 16
    for c in range(2):
        tr.observe(torch.arange(c * 1000, c * 1000 + HH * WW), _scene(HH, WW, boxes, 8, 0.0, g), (1, HH, WW))
    small = [1000 + y * WW + x for y in range(6, 8) for x in range(6, 8)]
    big = [1000 + y * WW + x for y in range(0, 4) for x in range(0, 4)]
    check('the smallest of five persistent subjects is past max_subjects', int(tr.membership(torch.tensor(small)).sum()) == 0, tr.stats())
    check('a larger persistent subject is kept', int(tr.membership(torch.tensor(big)).sum()) == 16)

    tr = SubjectTracker(max_proto=3)
    for c in range(10):
        blocks = [(0, 3, 0, 3, 1), (0, 3, 4, 7, 2 + c)]
        tr.observe(torch.arange(c * 200, c * 200 + H * W), _scene(H, W, blocks, 16, 0.0, g), (1, H, W))
    check('the bank stays capped', tr.stats()['n_proto'] <= 3, tr.stats())
    check('the persistent subject survives a flood of one-off blobs', int(tr.membership(torch.tensor([9 * 200 + y * W + x for y in range(0, 3) for x in range(0, 3)])).sum()) == 9, tr.stats())

    try:
        SubjectTracker().observe(torch.arange(3), torch.zeros(4, 2), (1, 2, 2))
        check('observe rejects a position/feature mismatch', False)
    except ValueError:
        check('observe rejects a position/feature mismatch', True)

    ids = torch.cat([torch.tensor([1, 7]), torch.full((H * W,), 9), torch.tensor([8])])
    feat = _scene(H, W, [(2, 5, 2, 5, 1)], D, 0.0, g)
    VCc = {0: feat.clone(), 1: feat.clone()}
    grid = torch.tensor([[1, H, W], [1, H, W]])
    tr = SubjectTracker()
    obs = make_observe(ids, VCc, grid, vtok=9, tracker=tr, spatial_merge=2)
    obs(0, 0, 2 + H * W)
    obs(1, 0, 2 + H * W)
    vis = torch.arange(2, 2 + H * W)
    check('make_observe ignores non-visual tokens and marks the subject', int(tr.membership(vis).sum()) == 9 and int(tr.membership(torch.tensor([0, 1, 2 + H * W])).sum()) == 0)
    saved_feat = VCc[0].clone()
    check('make_observe does not rewrite the visual features', torch.equal(VCc[0], saved_feat))

    u = torch.tensor([[10.0, 3.0, 2.9, 0.0], [0.0, 0.0, 0.0, 0.0]])
    member = torch.tensor([0.0, 0.0, 1.0, 1.0])
    u_before = u.clone()
    same = stack_subject_bonus(u, torch.zeros(4), 0.5)
    check('all-zero membership returns the same tensor', same is u)
    check('alpha 0 returns the same tensor', stack_subject_bonus(u, member, 0.0) is u)
    check('mode score returns the same tensor', RETSC(u, torch.arange(4), 2) is u)
    s = stack_subject_bonus(u, member, 0.5)
    mu = 15.9 / 4.0
    bonus = 0.5 * mu
    expect = torch.tensor([[10.0, 3.0, 2.9 + bonus, 0.0 + bonus], [0.0, 0.0, 0.0, 0.0]])
    check('bonus equals alpha times the per-head mean of max(u, 0)', torch.allclose(s, expect), s.tolist())
    check('non-subject entries stay bitwise equal to u_j', torch.equal(s[:, :2], u[:, :2]) and torch.equal(s[1], u[1]))
    check('subject entries with a positive scale increase', bool((s[0, 2:] > u[0, 2:]).all()))
    check('stacking does not mutate u_j', torch.equal(u, u_before))
    neg = torch.tensor([[-4.0, 5.0]])
    sn = stack_subject_bonus(neg, torch.tensor([1.0, 0.0]), 0.5)
    check('a negative later-use score still receives a non-negative bonus', float(sn[0, 0]) > float(neg[0, 0]) and torch.equal(sn[:, 1:], neg[:, 1:]))
    soft = stack_subject_bonus(torch.tensor([[4.0, 4.0]]), torch.tensor([0.5, 0.0]), 1.0)
    check('a soft membership scales the bonus', abs(float(soft[0, 0]) - 6.0) < 1e-5 and float(soft[0, 1]) == 4.0)
    empty = torch.zeros(2, 0)
    check('an empty leaving batch is unchanged', stack_subject_bonus(empty, torch.zeros(0), 0.5) is empty)

    idx_b, _ = retain_indices(u[:1], member, cap=2, alpha=0.5)
    idx_u, _ = retain_indices(u[:1], member, cap=2, alpha=0.0)
    check('same budget keeps exactly cap entries', idx_b.shape == (1, 2) and idx_u.shape == (1, 2))
    check('without the bonus the top two are the highest u_j', set(idx_u[0].tolist()) == {0, 1}, idx_u.tolist())
    check('the bonus swaps in the near-tie subject and leaves the zero-use subject out', set(idx_b[0].tolist()) == {0, 2}, idx_b.tolist())
    saved = dict(RETS)
    try:
        RETS['mode'] = 'nope'
        try:
            RETSC(u, torch.arange(4), 2)
            check('unknown retention mode raises', False)
        except ValueError:
            check('unknown retention mode raises', True)
        RETS['mode'] = 'recent'
        rec = RETSC(u, torch.tensor([4, 5, 6, 7]), 2)
        check('recent score is the token position on every head', torch.equal(rec, torch.tensor([[4.0, 5.0, 6.0, 7.0], [4.0, 5.0, 6.0, 7.0]])))
        RETS['mode'] = 'subject'
        RETS['alpha'] = 0.5
        RETS['tracker'] = None
        RETS['_lv'] = None
        try:
            RETSC(u, torch.arange(4), 2)
            check('subject mode without a tracker raises', False)
        except RuntimeError:
            check('subject mode without a tracker raises', True)
    finally:
        RETS.clear()
        RETS.update(saved)

    _fake_stream_check(cases, check)
    from yolo_subject import self_check_yolo, self_check_yolo_ocr
    self_check_yolo(check)
    self_check_yolo_ocr(check)
    measured = dict(
        cases=len(cases),
        bonus_example=dict(u=[10.0, 3.0, 2.9, 0.0], member=[0, 0, 1, 1], alpha=0.5, mu=mu, scores=s[0].tolist(),
                           kept_with_bonus=idx_b[0].tolist(), kept_without_bonus=idx_u[0].tolist(), cap=2),
        lvbench='not_run',
    )
    return cases, measured


if __name__ == '__main__':
    import json
    names, measured = self_check()
    print(json.dumps(dict(pass_=True, n=len(names), measured=measured), indent=2))
