"""Run python scripts/acl27/audit_job8.py DIRECTORY with both released JSON/log
archives extracted alongside their SHA256SUMS files. Writes trace.csv there.
Verifies text files and frame inventory only. No visual scoring or GPU required.
Columns intro_slots count retained latent indices 17..50 immediately before
the final chunk. Output lists follow storyboard subject order for return clips.
"""

import json, hashlib, ast, csv
from pathlib import Path
from collections import Counter
from statistics import mean
import sys

folder = Path(sys.argv[1])
h = Path(__file__).with_name("h3.py")
env = {}
exec(
    compile(
        ast.Module(
            body=[
                x
                for x in ast.parse(h.read_text()).body
                if isinstance(x, (ast.Assign, ast.FunctionDef))
            ],
            type_ignores=[],
        ),
        str(h),
        "exec",
    ),
    env,
)
# Check the published manifests before relying on their per-file hashes.
for tag, expected in [
    ("061d6de", "85f1d69c8bee54f619a519fc225da3bc085fdb589f7be5cb53c923eae1786225"),
    ("7feab6c", "b99b62e75965bf8bb176c3ae86ae4f21c57940d870b0b6aa4819298258cfdea7"),
]:
    assert (
        hashlib.sha256(
            (folder / ("SHA256SUMS_" + tag + ".txt")).read_bytes()
        ).hexdigest()
        == expected
    )
rows = []
coverage = Counter()
for rev in ("061d6de", "7feab6c"):
    (root,) = [d for d in folder.glob(rev + "*") if d.is_dir()]
    sums = {
        p: h
        for h, p in (
            l.split()
            for l in (folder / ("SHA256SUMS_" + rev + ".txt")).read_text().splitlines()
        )
    }
    files = [*root.rglob("run.json"), *root.rglob("*.log")]
    assert len(files) == (88 if rev == "061d6de" else 14)
    for p in files:
        assert (
            hashlib.sha256(p.read_bytes()).hexdigest()
            == sums[str(p.relative_to(folder))]
        )
    for p in root.rglob("run.json"):
        r = json.loads(p.read_text())
        s = r["stage"]
        m = r["metrics"]
        n = m["num_chunks"]
        part = int(p.parent.name)
        i, mode, policy, k = env["plan"](s, n)[part]
        assert r["revision"] == root.name and r["upstream"] == env["UPSTREAM"]
        assert (r["subject"], r["mode"], r["policy"], r["seed"]) == (
            i,
            mode,
            policy,
            27000 + i,
        )
        assert r["prompts"] == env["storyboard"](i, mode, n) and r[
            "cut_chunks"
        ] == list(env["cut_chunks"](mode, n))
        assert k == n and r["frame_count"] == 55 * n + 1 and len(r["trace"]) == n - 1
        assert all(
            str(p.parent.relative_to(folder) / f"{j:04}.png") in sums
            for j in range(r["frame_count"])
        )
        assert (m["width"], m["height"], m["num_inference_steps"]) == (768, 448, 16)
        logs = list((root / "logs").glob(f"8_{s}_{part}_*.log"))
        assert (
            len(logs) == 1
            and f"GPU_DONE 8 {s} {part} {root.name}" in logs[0].read_text()
        )
        coverage[s] += 1
        prev = []
        for t, step in enumerate(r["trace"]):
            a = step["input_frames"]
            b = step["kept"]
            assert (
                a == prev + list(range(t * 17, (t + 1) * 17))
                and sorted(set(b)) == b
                and set(b) <= set(a)
            )
            if policy != "full":
                assert len(b) == min(18, len(a)) and b[-12:] == a[-12:]
                if policy == "recent":
                    assert b == a[-18:]
                else:
                    assert b[0] == 0
            prev = b
        if s == "main":
            assert all(set(t["probes"]) == {8} for t in r["trace"])
            assert n == 12 and m["budget_frames"] == 18
            rows.append(
                dict(
                    subject=i,
                    mode=mode,
                    policy=policy,
                    intro_slots=sum(17 <= j < 51 for j in prev),
                    seconds=sum(
                        m["total_" + x + "_s"] for x in ["denoise", "prefill", "decode"]
                    ),
                    peak_gb=r["peak_including_decode"] / 1e9,
                    peak_kv_gib=m["peak_kv_cache_gib"],
                    max_input=max(len(x["input_frames"]) for x in r["trace"]),
                )
            )
assert len({(x["subject"], x["mode"], x["policy"]) for x in rows}) == 40
assert coverage == {"main": 40, "pilot": 8, "reference": 2, "smoke": 1}
print(coverage, max(x["peak_gb"] for x in rows), sum(x["seconds"] for x in rows) / 3600)
rows.sort(key=lambda x: (x["mode"], x["policy"], x["subject"]))
for pol in env["POLICIES"]:
    g = [x for x in rows if x["policy"] == pol]
    print(
        pol,
        [x["intro_slots"] for x in g if x["mode"] == "return"],
        mean(x["seconds"] for x in g),
        max(x["max_input"] for x in g),
        max(x["peak_kv_gib"] for x in g),
    )
with open(folder / "trace.csv", "w") as f:
    w = csv.DictWriter(f, fieldnames=rows[0])
    w.writeheader()
    w.writerows(rows)
