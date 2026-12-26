"""Team-only CPU checks on returned files. No model imports or GPU needed."""

import argparse
import csv
import json
import random
import shutil
from pathlib import Path

import numpy as np


def score(q, shift=0):
    return int((np.argmax(q["logits"][shift]) + shift) % 4 == q["gt"])


def screen(root):
    for stage in ("read", "read-blank"):
        rows = [
            json.loads((root / f"job9/{stage}/{i}.json").read_text())
            for i in range(30, 34)
        ]
        correct = sum(
            score(q) for row in rows for q in row["policies"]["full"]["answers"]["0"]
        )
        print(
            stage,
            correct,
            "/ 20",
            (
                "check prompt leakage"
                if stage.endswith("blank")
                else f"readability pass={correct>=18}"
            ),
        )


def paired(root, job):
    path = root / f"job{job}/main"
    files = sorted(path.glob("*.json"))
    assert len(files) == (103 if job == 4 else 30)
    rows = [json.loads(f.read_text()) for f in files]
    assert len({x["revision"] for x in rows}) == 1
    if job == 4:
        data = (
            Path(__file__).resolve().parents[2]
            / "tasks/GPU_HANDOFF_2026-12-23_data/lvb_full_stream.template.jsonl"
        )
        expected = {}
        for line in data.read_text().splitlines():
            x = json.loads(line)
            expected.setdefault(x["video_rel"], {})[x["id"]] = x["gt"]
        assert {x["key"] for x in rows} == set(expected)
        assert all(f.with_suffix(".npz").is_file() for f in files)
    else:
        assert {x["key"] for x in rows} == set(range(30))
    policies = (
        ["base", "arrival", "w1", "w4", "sum", "rescore"]
        if job == 4
        else ["base", "recent", "rand", "arrival", "full"]
    )
    draws = np.random.default_rng(27020).integers(len(rows), size=(10000, len(rows)))
    for delay in ["end"] if job == 4 else ["60", "300", "900", "1800"]:
        totals = []
        flips = np.zeros((len(policies), 2), int)
        for row in rows:
            ans = [row["policies"][p]["answers"][delay] for p in policies]
            truth = {q["id"]: q["gt"] for q in ans[0]}
            assert len(truth) == len(ans[0])
            if job == 4:
                assert truth == expected[row["key"]]
            else:
                assert set(truth) == {row["key"] * 5 + i for i in range(5)}
            assert all(
                [(q["id"], q["gt"]) for q in a] == list(truth.items()) for a in ans
            )
            acc = np.array(
                [
                    [[score(q, k) for k in range(4 if job == 4 else 1)] for q in a]
                    for a in ans
                ]
            )
            hits = acc[:, :, 0]
            flips[:, 0] += ((hits[0] == 1) & (hits == 0)).sum(1)
            flips[:, 1] += ((hits[0] == 0) & (hits == 1)).sum(1)
            totals.append([len(truth), *hits.sum(1), *acc.mean(2).sum(1)])
        t = np.array(totals)
        agg = t.sum(0)
        b = t[draws].sum(1)
        print("delay", delay, "questions", agg[0])
        for j, p in enumerate(policies, 1):
            ci = np.percentile(100 * (b[:, 1] - b[:, j]) / b[:, 0], [2.5, 97.5])
            print(
                p,
                "accuracy",
                100 * agg[j] / agg[0],
                "order mean",
                100 * agg[j + len(policies)] / agg[0],
                "base minus policy",
                100 * (agg[1] - agg[j]) / agg[0],
                "interval",
                ci,
                "flips",
                flips[j - 1],
            )


def blind(root, dest):
    # Keep mapping outside the folder seen by the scorer.
    records = sorted((root / "job8").glob("main-*/*/run.json"))
    assert len(records) == 40 and len({p.parent.parent for p in records}) == 1
    random.SystemRandom().shuffle(records)
    dest.mkdir(parents=True, exist_ok=False)
    with (
        (dest / "ratings.csv").open("w") as file,
        (dest.parent / (dest.name + "-private.csv")).open("x") as key,
    ):
        writer = csv.writer(file)
        writer.writerow(
            [
                "clip",
                "introduced",
                "absent_in_middle",
                "returns",
                "same_colour",
                "same_accessory",
                "continuity",
                "notes",
            ]
        )
        for i, p in enumerate(records):
            run = json.loads(p.read_text())
            label = f"clip{i:02}"
            csv.writer(key).writerow(
                [label, p.parent.name, run["mode"], run["policy"], run["subject"]]
            )
            writer.writerow([label] + [""] * 7)
            folder = dest / label
            folder.mkdir()
            for j in range(run["frame_count"]):
                shutil.copyfile(p.parent / f"{j:04}.png", folder / f"{j:04}.png")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("action", choices=["read", "job4", "job9", "blind"])
    ap.add_argument("--dest", type=Path, default=Path("blind"))
    args = ap.parse_args()
    if args.action == "read":
        screen(args.root)
    elif args.action == "blind":
        blind(args.root, args.dest)
    else:
        paired(args.root, int(args.action[-1]))
