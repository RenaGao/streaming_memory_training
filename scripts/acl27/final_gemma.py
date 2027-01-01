"""Job 10: Gemma 4 E4B. Uses the processor, attention readers, cache and question pass of gemma1.py."""

import os, time
from types import ModuleType
import torch
from final_common import JOBS, OVO
from final_store import Store


def reference():
    # gemma1.py runs on import. Load its unchanged initialization and functions
    # without parsing argv, running its dataset loop, or writing to archived paths.
    path = OVO / "gemma1.py"
    src = path.read_text()
    imports = src[: src.index("ap = argparse.ArgumentParser()")]
    definitions = src[
        src.index("pr = AutoProcessor.from_pretrained") : src.index("\nQALL = ")
    ]
    ref = ModuleType("gemma1")
    ref.__dict__.update(MP=os.environ["GEMMA_MODEL"], DEV="cuda", WN=1024, NCHK=32)
    exec(compile(imports + definitions, str(path), "exec"), ref.__dict__)
    assert ref.OWN_G == [5, 11, 17, 23] and ref.READERS[23] == [23, 29, 35, 41]
    return ref


def streamed(ref, F, FID, policy):
    C = ref.GC(8192 + 2048)
    ref.fwd(ref.PRE, None, 0, C)
    p = len(ref.PRE)
    h = C.bk[ref.OWN_G[0]].size(1)
    store = Store(policy, p, ref.OWN_G, h, ref.DEV)
    for ids, feats in zip(FID, F, strict=True):
        ref.CAP.update(on=True, W={})
        ref.fwd(ids, feats, store.end, C)
        ref.CAP["on"] = False
        C.prune_sliding()
        weights = ref.CAP.pop("W")
        votes = {}
        for i in ref.OWN_G:
            boundary = p + store.ids[i].size(1)
            votes[i] = []
            for reader in ref.READERS[i]:
                w = weights[reader][0]

                # Keep the original recent-slice reduction order for exact reference parity.
                def mass(a, b):
                    return (
                        w[:, :, a:b]
                        .float()
                        .reshape(h, ref.NH // h, len(ids), b - a)
                        .sum((1, 2))
                    )

                end = w.size(2) - len(ids)
                votes[i].append(
                    torch.cat(
                        [mass(0, boundary), mass(boundary, end), mass(end, w.size(2))],
                        1,
                    )
                )
        ref.CAP["W"] = {}
        n = store.step(len(ids), votes, C.gather)
        assert n <= 8192 and all(C.n[i] == n for i in ref.OWN_G)
    return C, store


class Gemma:
    def __init__(self):
        self.ref = reference()

    def run(self, v, qs, smoke):
        r = self.ref
        n = int(max(q["realtime"] for q in qs))
        F, first = r.load(qs[0]["video"], min(180, n) if smoke else n)
        assert 0 < F.shape[1] <= 70
        ids = [r.frame_ids(i, i == 0, F.shape[1]) for i in range(len(F))]
        check = r.checks(F, ids, qs[0], first, F.shape[1]) if smoke else {}
        if smoke:
            assert check["pass"], check
        out = {}
        for p in JOBS["10"][2]:
            t = time.monotonic()
            C, store = streamed(r, F, ids, p)
            if smoke and p == "base":
                expected, a, _ = r.stream(F, ids, "ours", 8192)
                assert a == store.end and expected.n == C.n
                for li, k in C.n.items():
                    for name in ("bk", "bv"):
                        assert torch.equal(
                            getattr(C, name)[li][:, :, :k],
                            getattr(expected, name)[li][:, :, :k],
                        ), (li, name)
                del expected
            answers = [
                dict(
                    id=q["id"],
                    gt=q["gt"],
                    logits=list(r.read(C, store.end, q).values()),
                )
                for q in qs
            ]
            out[p] = dict(
                answers={"end": answers},
                seconds=time.monotonic() - t,
                **store.summary(),
            )
            del C, store
        return dict(
            chunks=len(F),
            nper=F.shape[1],
            policies=out,
            checks=check,
            store_layers=r.OWN_G,
        )
