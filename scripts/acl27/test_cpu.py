"""Run with PYTHONPATH=<repo>:<pinned h3 checkout>. No weights or CUDA."""

import ast
import json
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile
import torch
import numpy as np
import qwen
import h3
import stimuli


def test_screen():
    with ZipFile(stimuli.BANK) as f:
        assert len(f.namelist()) == 309 and f.testzip() is None
        m = json.loads(f.read("manifest.json"))
        assert m == json.loads(json.dumps(list(stimuli.designs())))
        for i, x in enumerate(m):
            assert len(x["sequence"]) == 360
            for j, q in enumerate(x["questions"]):
                assert q["options"][q["gt"]] == x["rows"][j][2][q["target_side"]][1]
        for bank in ("similar", "unrelated"):
            for j in range(5):
                assert sum(
                    x["rows"][j][-1] == x["questions"][j]["target_side"]
                    for x in m[:30]
                    if x["activity"] == bank
                ) in (7, 8)
    for blank in (True, False):
        _, img = stimuli.frame_pairs(30, 0, blank)
        assert img.shape == (16, 256, 448, 3) and (np.std(img) == 0) == blank


def test_h3():
    for policy in (*h3.POLICIES, "full"):
        trace = []
        cache = h3.cache_type(policy, 11, trace)(
            num_layers=2,
            num_heads=1,
            head_dim=2,
            grid_h=2,
            grid_w=2,
            config=h3.config(policy),
            store_device="cpu",
        )
        for k in range(6):
            if k:
                for li in (0, 1):
                    for _ in range(8):
                        cache.add_layer_scores(li, torch.ones(cache.seq_len))
                cache.evict_if_needed()
                cache.decay_scores()
            for li in (0, 1):
                v = torch.ones(1, 68, 1, 2)
                cache.append_layer_kv(
                    li, v, v, list(range(k * 17, k * 17 + 17)) if not li else None
                )
        assert len(trace) == 5
        assert len(cache.frame_ids) == (102 if policy == "full" else 35)
        if policy == "frozen":
            assert cache.attn_scores[0][0] == 8
    assert [
        len(h3.plan(stage, 12)) for stage in ["smoke", "pilot", "main", "reference"]
    ] == [1, 8, 40, 2]
    assert h3.cut_chunks("return", 5) == (3, 4)
    assert h3.cut_chunks("return", 6) == (3, 5)
    assert h3.cut_chunks("return", 12) == (3, 11)
    assert h3.cut_chunks("continuous", 12) == ()


def test_windows(nlayers=8):
    # Execute the actual archived reference on fake cache tensors without importing model code.
    torch.set_num_threads(1)

    def fwd(S, a, b, cache, ks=()):
        if cache is None:
            cache = SimpleNamespace(
                layers=[
                    SimpleNamespace(keys=torch.empty(1, 1, 0, 1))
                    for _ in range(nlayers)
                ]
            )
        for layer in cache.layers:
            layer.keys = torch.cat(
                [layer.keys, torch.arange(a, b).view(1, 1, -1, 1)], 2
            )
            layer.values = layer.keys.clone()
        return cache

    def att(q, K):
        return (K[0, :, :, 0] * 1.1 + q).sin()[:, None, :].add(1)

    env = dict(
        DEV="cpu",
        FULL=list(range(nlayers)),
        CAP={},
        NKVH={},
        fwd=fwd,
        att_=att,
        queries=lambda H, li, pos, n: pos.flatten()[0],
        torch=torch,
        WN=1024,
        NL=nlayers,
        FACL=[2] * (nlayers // 2) + [0] * (nlayers // 2),
    )
    qwen.ref = SimpleNamespace(**env)
    lib = Path(__file__).resolve().parents[2] / "experiments/ovo_bench/m100lib.py"
    func = next(
        x
        for x in ast.parse(lib.read_text()).body
        if getattr(x, "name", None) == "stream100"
    )
    exec(compile(ast.Module(body=[func], type_ignores=[]), str(lib), "exec"), env)
    edges = np.cumsum([7] + [120, 125, 124, 126] * 40).tolist()
    spans = list(zip(edges, edges[1:]))
    S = dict(P=7, spans=spans, VC={}, pos=torch.arange(edges[-1])[None, None, :])
    vc = [torch.ones(1)] * len(spans)
    ref = env["stream100"](
        S, 5, vc, [min(b, 8192) for _, b in spans], [0] * len(spans)
    )[0]
    traces = {}
    for p in set(qwen.WINDOWS + qwen.SCREEN + ("inclusive",)):
        log = traces.setdefault(p, {}) if p in ("base", "inclusive") else None
        c, ids, evicted = qwen.stream(S, 5, vc, p, lambda *x: None, log, True)
        if p == "base":
            for a, b in zip(c.layers, ref.layers):
                assert torch.equal(a.keys, b.keys) and torch.equal(a.values, b.values)
            assert log["lag_mass_count"][1].sum() > 0
        if p != "full":
            assert evicted and np.all(np.diff(ids, axis=-1) > 0)
    # Fake attention is independent of retained history, so check every exit.
    own, future = traces["base"]["scores"]
    exited = traces["base"]["exit_second"] >= 0
    np.testing.assert_allclose(
        traces["inclusive"]["scores"][1][..., exited],
        (own + future)[..., exited],
        rtol=1e-5,
        atol=1e-7,
    )
    for p, expected in dict(
        inclusive=[5, 6, 4],
        arrival=[3, 3, 4],
        base=[5, 6, 0],
        w1=[5, 3, 0],
        w4=[5, 6, 0],
        sum=[5, 6, 0],
        rescore=[2, 3, 0],
    ).items():
        old, recent, _ = qwen.update(
            p,
            torch.tensor([[2.0]]),
            torch.tensor([[3.0, 3.0]]),
            torch.arange(6.0)[None, None, :][:, :, :5],
            torch.tensor([1, 2]),
            1,
        )
        assert recent.tolist()[0] == expected, (p, recent)
        assert old.item() == {"sum": 3, "rescore": 1}.get(p, 2)


if __name__ == "__main__":
    test_screen()
    test_h3()
    test_windows()
    test_windows(16)
    print("PASS screen, H3, Qwen reference and policies")
