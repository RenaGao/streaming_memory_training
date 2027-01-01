"""Paper-team analysis only. Pass the returned job14 directory and Job 4 main directory."""

import argparse
import json
from pathlib import Path
import numpy as np
from job14 import validate
from window14 import POLICIES, TOKR


def analyse(folder, job4):
    protocol = json.loads((folder / "passed.json").read_text())
    files = sorted((folder / "main").glob("*.json"))
    assert len(files) == 103
    ids = set()
    times = {p: [] for p in TOKR}
    scores = []
    sizes = []
    for f in files:
        row = json.loads(f.read_text())
        prior = json.loads((job4 / f.name).read_text())
        assert (
            prior["stage"] == "main"
            and prior["key"] == f.stem
            and row["chunks"] == prior["chunks"]
        )
        qs = prior["policies"]["base"]["answers"]["end"]
        validate(row, f.stem, "main", protocol, qs, prior["seed"])
        for q in qs:
            assert q["id"] not in ids
            ids.add(q["id"])
        sizes.append(len(qs))
        for p in TOKR:
            times[p].append(row["policies"][p]["mean_counted"])
        scores.append(
            np.array(
                [
                    [
                        (np.asarray(q["pred"]) == q["gt"]).astype(int)
                        for q in row["policies"][p]["answers"]["end"]
                    ]
                    for p in POLICIES
                ]
            )
        )
    assert len(ids) == 1549
    draws = np.random.default_rng(27).integers(103, size=(10000, 103))
    denom = np.array(sizes)[draws].sum(1)
    for n in [1, 4]:
        for name, ref in [(x, "base") for x in POLICIES] + [("rank_settles", "w2")]:
            j, k = POLICIES.index(name), POLICIES.index(ref)
            arrays = [v[:, :, :n].mean(2) for v in scores]
            a = np.concatenate([v[j] for v in arrays])
            b = np.concatenate([v[k] for v in arrays])
            sums = np.array([(v[j] - v[k]).sum() for v in arrays])
            lo, hi = np.percentile(100 * sums[draws].sum(1) / denom, [2.5, 97.5])
            print(
                json.dumps(
                    dict(
                        orders=n,
                        variant=name,
                        reference=ref,
                        accuracy=100 * a.mean(),
                        reference_accuracy=100 * b.mean(),
                        delta=100 * (a - b).mean(),
                        lo=lo,
                        hi=hi,
                        wins=int((a > b).sum()),
                        losses=int((a < b).sum()),
                        counted_seconds=np.mean(times[name]) if name in times else None,
                    ),
                    allow_nan=False,
                )
            )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=Path)
    ap.add_argument("job4", type=Path)
    args = ap.parse_args()
    analyse(args.folder, args.job4)
