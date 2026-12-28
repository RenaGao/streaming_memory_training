"""Final GPU queue. run_final.sh sets the checkout and CUDA environment."""

import argparse, os, sys, json, subprocess, time, zipfile
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from final_common import JOBS, OVO, ROOT, split, validate, write, digest


def run_delta(keys, groups, folder, smoke):
    # m171 implements DSorig via m156 and has an exit-0 path for failed videos.
    # Recheck every expected file even after a nominally successful subprocess.
    raw = folder / "raw"
    raw.mkdir(exist_ok=True)
    cmd = [
        sys.executable,
        str(OVO / "m171.py"),
        "--videos=" + ",".join(keys),
        "--outdir",
        os.path.relpath(raw, OVO),
        "--streams",
        "DSorig,base" if smoke else "DSorig",
    ]
    subprocess.run(cmd, check=True, cwd=OVO)
    for v in keys:
        f = raw / (v + ".jsonl")
        assert f.is_file(), f
        *rows, meta = map(json.loads, f.read_text().splitlines())
        assert (
            meta["video"] == v and meta["P"] == 14 and meta["facl"] == [2] * 4 + [0] * 4
        )
        if smoke:
            assert (
                meta["smoke"]["stream150_base_eq_stream100"]
                and meta["n_evict"]["DSorig"] > 0
            )
        slots = meta["old_per_layer"]["DSorig"]
        assert (
            len(slots) == 8
            and len(set(slots)) == 1
            and 0 <= slots[0] <= 8192 - meta["P"]
        )
        answers = []
        for q, r in zip(groups[v], rows, strict=True):
            assert (r["id"], r["gt"], r["video"], r["qid"], r["track"]) == (
                q["id"],
                q["gt"],
                v,
                q["qid"],
                q["track"],
            )
            scores = np.array([r["lg"][f"DSorig@o{k}"] for k in range(4)])
            assert scores.shape == (4, 5) and np.isfinite(scores).all()
            answers.append(dict(id=r["id"], gt=r["gt"], logits=scores[:, :4].tolist()))
        yield v, dict(
            chunks=meta["nC"],
            seed=0,
            policies={
                "DSorig": dict(
                    answers={"end": answers},
                    seconds=meta["sec"]["stream_DSorig"],
                    old_per_layer=slots,
                )
            },
            peak_gb=meta["gb_peak"],
        )


def qwen_gpu(job):
    import qwen

    sys.path.insert(0, str(OVO))
    import m100lib as ref

    qwen.ref = ref
    n = 16 if job == "6b" else 8
    assert ref.FULL == list(range(3, 4 * n, 4)) and ref.FACL == [2] * (n // 2) + [0] * (
        n // 2
    )
    return qwen


# Reviewed diagnostic from issue #20, comment 8134613296. It passed cache
# parity but differed on one wrong answer. The archive gate did not pass.
REVIEWED_4B = dict(
    revision="9c8de3511e8e26282a2031a616b6f3ad2f37417b",
    job="6a",
    config="57110848d910672e3ebc6a62c28d0c07b6336b10bee0583e0afca209dfaaa853",
    protocol="4d643df1234994dad3af75ee9475aadebe2084e4456ffabd977c44357ab70110",
)
ARCHIVE_4B = "efee287cff007071c0d125388b8988072d692d4187d0ea250a33886492052407"


def predictions_4b(q):
    """Map each cyclic order back to the original zero-based option indices."""
    logits = np.asarray(q["logits"])
    assert logits.shape == (4, 4) and np.isfinite(logits).all()
    displayed = logits.argmax(axis=1)
    return dict(
        displayed=displayed.tolist(),
        original=((displayed + np.arange(4)) % 4).tolist(),
        # ovo-115 used Python rounding to four decimal places before argmax.
        archive_choice=int(np.argmax([round(float(a), 4) for a in logits[0]])),
    )


def diagnostic_4b(result, questions):
    truth = {q["id"]: q["gt"] for q in questions}
    assert result["key"] == "iA_69g87Ilw" and len(truth) == 14
    assert (
        result["control"]["shape"]
        == result["policies"]["rand"]["shape"]
        == result["policies"]["arrival"]["shape"]
    )
    for policy in (result["control"], *result["policies"].values()):
        answers = policy["answers"]["end"]
        assert len(answers) == 14 and {q["id"]: q["gt"] for q in answers} == truth
        assert all(q["predictions"] == predictions_4b(q) for q in answers)
    return digest(
        sorted(
            (q["id"], q["predictions"]["archive_choice"])
            for q in result["control"]["answers"]["end"]
        )
    )


def scale(module, job, v, qs, smoke):
    ref = module.ref
    video = ref.Vid(v)
    n = min(180, video.nC) if smoke and job == "6b" else video.nC
    ks = list(range(n))
    inp = ref.build_inp(video.frames(ks), ks, n)
    S = ref.build_gpu(inp)
    S["ks"] = ks
    features = ref.vision_all(S)
    seed = int(json.loads((OVO / "r47_seed_index.json").read_text())[v])
    out = {}
    modes = JOBS[job][2]
    if smoke and job == "6a":
        modes = ("base", *modes)
    quotas = []
    for p in modes:
        start = time.monotonic()
        log = {} if smoke and p == "base" else None
        cache, ids, evicted = module.stream(
            S, seed, features, p, lambda c, k: None, log, smoke
        )
        assert evicted
        if log is not None:
            baseline, _, _ = ref.stream100(
                S, seed, features, [min(8192, b) for _, b in S["spans"]], [0] * n
            )
            module.identical(cache, baseline)
            del baseline
        quotas.append(ids.shape)
        answers = module.read(cache, S, n - 1, qs, 4)
        if job == "6a" and smoke:
            for q in answers:
                q["predictions"] = predictions_4b(q)
        out[p] = dict(
            answers={"end": answers},
            seconds=time.monotonic() - start,
            shape=list(ids.shape),
        )
        del cache
    assert len(set(quotas)) == 1
    if smoke and job == "6a":
        assert v == "iA_69g87Ilw"
        control = out.pop("base")
    else:
        control = None
    return dict(
        chunks=n,
        seed=seed,
        policies=out,
        control=control,
        store_layers=ref.FULL[: len(ref.FULL) // 2],
    )


def checkpoint(job):
    root = Path(os.environ[JOBS[job][0]])
    cfg = json.loads((root / "config.json").read_text())
    kind, n = {
        "11": ("qwen3_vl", 36),
        "10": ("gemma4", 42),
        "12": ("qwen3_5", 32),
        "6a": ("qwen3_5", 32),
        "6b": ("qwen3_5", 64),
        "9c": ("qwen3_5", 32),
    }[job]
    tc = cfg["text_config"]
    assert cfg["model_type"] == kind and tc["num_hidden_layers"] == n, (kind, n)
    if job in ("6a", "9c", "12"):
        assert tc["hidden_size"] == (2560 if job == "6a" else 4096)
    return digest(cfg)


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("job", choices=JOBS)
    ap.add_argument("stage", choices=["smoke", "main"])
    ap.add_argument("part", type=int)
    args = ap.parse_args()
    sys.argv = sys.argv[:1]
    job, stage, part = args.job, args.stage, args.part
    smoke = stage == "smoke"
    keys, groups = split(job, stage, part)
    if job == "9c":
        import stimuli

        with zipfile.ZipFile(stimuli.BANK) as bank:
            groups = {
                x["session"]: x["questions"]
                for x in json.loads(bank.read("manifest.json"))
            }
    conf = checkpoint(job)
    rev = os.environ["REV"]
    parent = Path(os.environ["ACL_OUTPUT"]) / rev / ("job" + job)
    folder = parent / stage
    folder.mkdir(parents=True, exist_ok=True)
    gate = parent / "smoke" / "passed.json"
    signature = dict(revision=rev, job=job, config=conf, protocol=digest(groups))
    if job == "6a" and not smoke:
        if dict(signature, revision=REVIEWED_4B["revision"]) != REVIEWED_4B:
            raise SystemExit(
                "4B config or dataset differs from the reviewed diagnostic"
            )
        assert JOBS[job][2] == ("rand", "arrival")
        signature["reviewed_diagnostic"] = REVIEWED_4B["revision"]
        print("4B controls only. Frozen is a separate ovo-115 run.", flush=True)
    elif not smoke:
        assert json.loads(gate.read_text()) == signature, "Run this job's smoke first"
    print("PLAN", job, stage, keys, signature, flush=True)

    def verify(v, result):
        assert result["key"] == v and result["signature"] == signature
        validate(job, result, groups[v], stage)
        if job == "6a" and not smoke:
            assert result["control"] is None
            assert (
                result["policies"]["rand"]["shape"]
                == result["policies"]["arrival"]["shape"]
            )

    todo = []
    for v in keys:
        path = folder / f"{v}.json"
        if path.exists():
            verify(v, json.loads(path.read_text()))
            print("RESUME", v)
        else:
            todo.append(v)
    if todo:
        if job in ("6a", "6b", "9c"):
            module = qwen_gpu(job)
        elif job == "10":
            from final_gemma import Gemma

            module = Gemma()
        elif job == "11":
            from final_vl import QwenVL

            module = QwenVL()
        elif job == "12":
            delta = run_delta(todo, groups, folder, smoke)
        for v in todo:
            torch.cuda.reset_peak_memory_stats()
            start = time.monotonic()
            if job == "12":
                key, result = next(delta)
                assert key == v
            elif job == "9c":
                work = folder / f".{v}.work.json"
                module.evaluate(
                    SimpleNamespace(job=9, stage=stage, blank=False, reverse=True),
                    v,
                    work,
                )
                result = json.loads(work.read_text())
                work.unlink()
            elif job in ("6a", "6b"):
                result = scale(module, job, v, groups[v], smoke)
            else:
                result = module.run(v, groups[v], smoke)
            torch.cuda.synchronize()
            result.setdefault("peak_gb", torch.cuda.max_memory_allocated() / 1e9)
            result.update(
                key=v,
                stage=stage,
                revision=rev,
                signature=signature,
                gpu=torch.cuda.get_device_name(),
                scheduler=os.getenv("SLURM_JOB_ID"),
            )
            verify(v, result)
            write(folder / f"{v}.json", result)
            print(
                "SAVED" if job == "6a" and smoke else "PASS",
                v,
                round(time.monotonic() - start, 2),
                result["peak_gb"],
                flush=True,
            )
    if job == "6a" and smoke:
        # Always compare the persisted result, including on resume. Never issue a main gate.
        (v,) = keys
        path = folder / f"{v}.json"
        saved = json.loads(path.read_text())
        verify(v, saved)
        observed = diagnostic_4b(saved, groups[v])
        print(
            "4B diagnostic saved",
            path,
            "B1 original-order digest",
            observed,
            flush=True,
        )
        if observed != ARCHIVE_4B:
            raise SystemExit("4B B1 disagreement. Return JSON and log. Hold main.")
        print("4B archive agreement. Diagnostic only. Hold main.", flush=True)
    elif smoke:
        write(gate, signature)
    print("GPU_DONE", job, stage, part, rev, len(keys), flush=True)


if __name__ == "__main__":
    main()
