"""CPU parity test. PYTHONPATH=. python scripts/acl27/test14.py"""

import ast
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from window14 import TOKR, POLICIES, sweep
from job14 import validate

torch.set_num_threads(1)
layers = list(range(3, 32, 4))


def fwd(S, a, b, cache, ks=None):
    if cache is None:
        cache = SimpleNamespace(
            layers=[SimpleNamespace(keys=torch.empty(1, 4, 0, 1)) for i in range(32)]
        )
    for li in layers:
        layer = cache.layers[li]
        layer.keys = torch.cat(
            [layer.keys, torch.arange(a, b).reshape(1, 1, -1, 1).expand(1, 4, -1, 1)],
            dim=2,
        )
        layer.values = layer.keys + 1
    return cache


def archive(ref):
    # Extract only the archived functions, avoiding imports that load the GPU model.
    path = Path(__file__).resolve().parents[2] / "experiments/ovo_bench/m162.py"
    tree = ast.parse(path.read_text())
    tree.body = [
        n
        for n in tree.body
        if isinstance(n, ast.FunctionDef)
        and n.name in ("tokwin", "stream150", "first_close_t")
    ]
    ns = dict(
        vars(ref),
        torch=torch,
        np=np,
        NL=8,
        TOKR=TOKR,
        AH=16,
        GRACE=2,
        WIN={"w2": 2, "w16": 16},
    )
    exec(compile(tree, str(path), "exec"), ns)
    return ns["stream150"]


def test():
    ref = SimpleNamespace(
        FULL=layers,
        WN=1024,
        DEV="cpu",
        FACL=[2] * 4 + [0] * 4,
        NKVH={},
        CAP={},
        fwd=fwd,
        queries=lambda *a, **kw: None,
        att_=lambda q, k: torch.rand(8, 2, k.shape[2]).softmax(-1),
    )
    arc = archive(ref)
    n = 158
    spans = [(14 + 123 * i, 14 + 123 * (i + 1)) for i in range(n)]
    S = dict(P=14, VC={}, spans=spans, pos=torch.zeros(3, 1, spans[-1][1]))
    features = [torch.tensor(0)] * n
    data = dict(stage="main", protocol={}, key="test", seed=17, policies={})
    q = dict(id=1, gt=2, logits=np.eye(4).tolist(), pred=[0, 2, 0, 2])
    for policy in POLICIES:
        c, layout, st, ids = sweep(ref, S, 17, features, policy)
        refcache, expected, stats, _ = arc(
            S,
            17,
            features,
            [min(8192, b) for _, b in spans],
            [0] * n,
            ref.FACL,
            "score" if policy == "base" else policy,
        )
        assert layout == expected and st["n_evict"] > 0
        assert np.array_equal(ids, torch.stack(stats["otok"][:4]).numpy())
        for li in layers:
            for name in ("keys", "values"):
                assert torch.equal(
                    getattr(c.layers[li], name), getattr(refcache.layers[li], name)
                )
        if policy in TOKR:
            assert (
                st["win_sum"] == stats["win_sum"]
                and st["win_n"] == stats["win_n"] == 16 * st["exit_n"]
            )
            st["mean_counted"] = st["win_sum"] / st["win_n"]
        data["policies"][policy] = dict(**st, layout=layout, answers={"end": [q]})
        print(policy, "matches ovo-162", st.get("mean_counted"))
    validate(data, "test", "main", {}, [q], 17)
    q["pred"][0] = 3
    try:
        validate(data, "test", "main", {}, [q], 17)
    except AssertionError:
        return
    raise AssertionError("invalid prediction accepted")


if __name__ == "__main__":
    test()
