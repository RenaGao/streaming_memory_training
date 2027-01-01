"""Job table, video split and output checks shared by the cross-model runs. No GPU or model imports."""

import json, hashlib, os
from pathlib import Path
import numpy as np
from streammem import paths

ROOT = Path(paths.ROOT)
OVO = Path(paths.OVO)
JOBS = {
    "11": ("QWEN_VL_MODEL", 32, ("base", "recent", "rand", "arrival", "sum")),
    "10": ("GEMMA_MODEL", 32, ("base", "arrival", "sum", "rescore")),
    "12": ("QWEN_9B_MODEL", 40, ("DSorig",)),
    "6a": ("QWEN_4B_MODEL", 32, ("rand", "arrival")),
    "6b": ("QWEN_27B_MODEL", 32, ("base", "rand", "arrival")),
    "9c": ("QWEN_9B_MODEL", 30, ("base", "arrival")),
}


def split(job, stage, part):
    count = JOBS[job][1]
    assert 0 <= part < (1 if stage == "smoke" else count)
    if job == "9c":
        return [33 if stage == "smoke" else part], {}
    file = (
        OVO / "data/videomme/vmme_stream.jsonl"
        if job == "12"
        else Path(paths.LVB_QFILE)
    )
    groups = {}
    seen = set()
    for line in file.read_text().splitlines():
        q = json.loads(line)
        assert q["id"] not in seen and len(q["options"]) == 4 and 0 <= q["gt"] < 4
        seen.add(q["id"])
        groups.setdefault(q["video_rel"], []).append(q)
    if job == "12":
        assert (
            len(groups) == 900
            and len(seen) == 2700
            and all(len(g) == 3 for g in groups.values())
        )
    else:
        template = (
            ROOT / "experiments/ovo_bench/question_files/lvb_full_stream.template.jsonl"
        )
        ref = {q["id"]: q for q in map(json.loads, template.read_text().splitlines())}
        assert len(groups) == 103 and seen == set(ref)
        for g in groups.values():
            for q in g:
                assert all(
                    q[k] == ref[q["id"]][k]
                    for k in ("video_rel", "question", "options", "gt", "realtime")
                )
    for g in groups.values():
        g.sort(key=lambda x: x["id"])
    lengths = {
        k: max(int(float(q["realtime"]) + 0.500001) for q in g)
        for k, g in groups.items()
    }
    keys = sorted(groups, key=lambda k: (lengths[k], k))
    if stage == "smoke":
        return [next(k for k in keys if lengths[k] >= 180)], groups
    parts = [[] for _ in range(count)]
    loads = [0] * count
    for k in reversed(keys):
        i = loads.index(min(loads))
        parts[i].append(k)
        loads[i] += lengths[k]
    return parts[part], groups


def digest(obj):
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def write(path, data):
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(data, allow_nan=False))
    tmp.replace(path)


def validate(job, result, questions, stage):
    assert result["revision"] == os.environ["REV"] and result["stage"] == stage
    assert set(result["policies"]) == set(JOBS[job][2])
    if job == "9c":
        assert result["reversed_activity"] and result["activity"] == (
            "unrelated" if result["key"] % 2 else "similar"
        )
        assert result["chunks"] == (188 if stage == "smoke" else 1808)
        assert 71000 + result["key"] == result["seed"]
        times = {"60", "180"} if stage == "smoke" else {"60", "300", "900", "1800"}
        truth = {5 * result["key"] + i: q["gt"] for i, q in enumerate(questions)}
    else:
        times = {"end"}
        truth = {q["id"]: q["gt"] for q in questions}
    for policy, r in result["policies"].items():
        assert set(r["answers"]) == times
        for ans in r["answers"].values():
            assert len(ans) == len(truth) and {q["id"]: q["gt"] for q in ans} == truth
            for q in ans:
                a = np.asarray(q["logits"])
                assert a.shape == (1 if job == "9c" else 4, 4) and np.isfinite(a).all()
        if job in ("10", "11"):
            age = r["age"]
            assert sum(age["eligible"]) >= sum(age["retained"]) > 0 and all(
                0 <= k <= n
                for k, n in zip(age["retained"], age["eligible"], strict=True)
            )
            assert r["evictions"] > 0
    if job in ("10", "11"):
        assert (
            len(
                {
                    (tuple(r["age"]["eligible"]), sum(r["age"]["retained"]))
                    for r in result["policies"].values()
                }
            )
            == 1
        )


def ages(widths, ids, prefix, cut):
    # Bin 0 is the newest fifth. Count all eligible token × layer × KV-head positions.
    birth = np.repeat(np.arange(len(widths)), widths)
    bins = (len(widths) - 1 - birth) * 5 // len(widths)
    stored = np.stack([x.cpu().numpy() for x in ids])
    assert (
        stored.min() >= prefix
        and stored.max() < cut
        and (np.diff(stored, axis=2) > 0).all()
    )
    return dict(
        eligible=(
            np.bincount(bins[: cut - prefix], minlength=5)
            * stored.shape[0]
            * stored.shape[1]
        ).tolist(),
        retained=np.bincount(bins[stored.ravel() - prefix], minlength=5).tolist(),
    )
