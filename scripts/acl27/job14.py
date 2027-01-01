"""Job 14. Matched 9B LVBench window ablations, independent of Jobs 4 and 13."""

import argparse
import json
import os
from pathlib import Path
import sys
import time
import numpy as np
import torch
from streammem import paths
import qwen
from window14 import POLICIES, TOKR, sweep


def save(path, row):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(row, allow_nan=False))
    tmp.replace(path)


def validate(row, key, stage, proto, questions, seed):
    assert row["protocol"] == proto and row["key"] == key and row["stage"] == stage
    assert row["seed"] == seed and set(row["policies"]) == set(POLICIES)
    assert stage != "smoke" or row["parity"] is True
    for name, p in row["policies"].items():
        assert p["layout"] == row["policies"]["base"]["layout"]
        assert p["n_evict"] > 0 and p["over_base_max"] == 0
        if name in TOKR:
            assert (
                p["hist_maxrel"] <= 1e-5
                and 0 < p["mean_counted"] <= p["exit_sum"] / p["exit_n"]
            )
        a = p["answers"]["end"]
        assert [(r["id"], r["gt"]) for r in a] == [
            (x["id"], x["gt"]) for x in questions
        ]
        for r in a:
            scores = np.asarray(r["logits"])
            assert scores.shape == (4, 4) and np.isfinite(scores).all()
            assert r["pred"] == ((scores.argmax(1) + np.arange(4)) % 4).tolist()


@torch.no_grad()
def evaluate(ref, key, seed, questions, stage, proto):
    smoke = stage == "smoke"
    video = ref.Vid(key)
    n = 180 if smoke else video.nC
    assert video.nC >= n
    frames = video.frames(list(range(n)))
    assert len(frames) == 2 * n
    inp = ref.build_inp(frames, list(range(n)), n)
    del frames
    S = ref.build_gpu(inp)
    S["ks"] = inp["ks"]
    assert len(S["spans"]) == n
    features = ref.vision_all(S)
    row = dict(
        key=key,
        seed=seed,
        chunks=n,
        protocol=proto,
        stage=stage,
        gpu=torch.cuda.get_device_name(),
        job=os.getenv("SLURM_JOB_ID"),
        kernel=str(ref.model.config._attn_implementation),
        policies={},
    )
    for policy in POLICIES:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.monotonic()
        cache, layout, st, ids = sweep(ref, S, seed, features, policy)
        if policy == "base":
            base = ids
        assert ids.shape == base.shape and ids.shape[:2] == (4, 4)
        assert st["exit_n"] == S["spans"][-1][1] - S["P"] - layout[0]["rec"]
        if policy in TOKR:
            assert st["win_n"] == st["exit_n"] * 16
            st["mean_counted"] = st["win_sum"] / st["win_n"]
        answers = qwen.read(cache, S, n - 1, questions, 4)
        if smoke and policy == "base":
            baseline, _, _ = ref.stream100(
                S, seed, features, [min(8192, b) for _, b in S["spans"]], [0] * n
            )
            qwen.identical(cache, baseline)
            assert qwen.read(baseline, S, n - 1, questions, 4) == answers
            del baseline
            row["parity"] = True
        for r in answers:
            r["pred"] = ((np.argmax(r["logits"], axis=1) + np.arange(4)) % 4).tolist()
        torch.cuda.synchronize()
        overlap = np.mean(
            [
                np.isin(x, y).mean()
                for x, y in zip(ids.reshape(16, -1), base.reshape(16, -1))
            ]
        )
        row["policies"][policy] = dict(
            **st,
            layout=layout,
            overlap=float(overlap),
            answers={"end": answers},
            seconds=time.monotonic() - start,
            peak_gb=torch.cuda.max_memory_allocated() / 1e9,
        )
        print(
            "DONE",
            key,
            policy,
            "overlap",
            overlap,
            "mean counted",
            st.get("mean_counted"),
            flush=True,
        )
        del cache
    if smoke:
        assert all(row["policies"][p]["overlap"] < 1 for p in POLICIES[1:])
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["smoke", "main"])
    ap.add_argument("part", type=int)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    smoke = a.stage == "smoke"
    assert 0 <= a.part < (1 if smoke else 32)
    proto = qwen.protocol()
    folder = a.out / "job14" / a.stage
    marker = folder.parent / "passed.json"
    if not smoke:
        assert (
            marker.is_file() and json.loads(marker.read_text()) == proto
        ), "Run the matching Job 14 smoke first"
    sys.argv = sys.argv[:1]
    sys.path.insert(0, paths.OVO)
    import m100lib as ref

    qwen.ref = ref
    assert ref.FULL == [3, 7, 11, 15, 19, 23, 27, 31] and ref.FACL == [2] * 4 + [0] * 4
    assert ref.model.config.text_config.hidden_size == 4096 and ref.WN == 1024
    seeds = json.loads(Path(paths.SEED_INDEX).read_text())
    lengths = {}
    for q in ref.QALL.values():
        v = q["video_rel"]
        lengths[v] = max(lengths.get(v, 0), ref.nvis(q["realtime"]))
    assert len(lengths) == 103 and len(ref.QALL) == 1549
    keys = sorted(lengths, key=lambda v: (lengths[v], v))
    folder.mkdir(parents=True, exist_ok=True)
    for key in [keys[51]] if smoke else keys[a.part :: 32]:
        questions = [
            ref.QALL[i] for i in sorted(ref.QALL) if ref.QALL[i]["video_rel"] == key
        ]
        if smoke:
            questions = questions[:3]
        target = folder / (key + ".json")
        seed = int(seeds[key])
        if target.exists():
            validate(
                json.loads(target.read_text()), key, a.stage, proto, questions, seed
            )
            print("RESUME", key)
        else:
            row = evaluate(ref, key, seed, questions, a.stage, proto)
            validate(row, key, a.stage, proto, questions, seed)
            save(target, row)
            print("PASS", target, flush=True)
    if smoke:
        save(marker, proto)
        print("WINDOW14_CHECK PASS")
    print("ALL_DONE", 14, a.stage, a.part)


if __name__ == "__main__":
    main()
