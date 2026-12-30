"""Jobs 4, 9 and 13. Reuse ovo-161's exact backbone and answer path."""

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path
import numpy as np
import torch

from streammem import paths
from stimuli import frame_pairs

WINDOWS = ("base", "arrival", "w1", "w4", "sum", "rescore")
SCREEN = ("base", "recent", "rand", "arrival", "full")


def update(policy, old, recent, attention, age, prefix, lag=None):
    heads, count = recent.shape
    boundary = prefix + old.size(1)

    def votes(lo, hi):
        return attention[:, :, lo:hi].sum(1).view(heads, -1, hi - lo).sum(1)

    if count:
        # Same advanced indexing and reduction order as m100lib.stream100.
        columns = boundary + torch.arange(count, device=attention.device)
        got = attention[:, :, columns].sum(1).view(heads, -1, count).sum(1)
        if lag is not None:
            lag[0].index_add_(0, age, got.sum(0).double())
            lag[1].index_add_(0, age, torch.full_like(age, heads, dtype=torch.float64))
        if policy == "rescore":
            recent = got
        elif policy in ("w1", "w4"):
            recent += got * (age <= int(policy[1]))
        elif policy != "arrival":
            recent += got
    if old.size(1) and policy in ("rescore", "sum"):
        delta = votes(prefix, boundary)
        old = delta if policy == "rescore" else old + delta
    own = votes(boundary + count, attention.size(-1))
    # Inclusive starts with own-chunk mass and uses the base update thereafter.
    incoming = own if policy in ("arrival", "inclusive") else torch.zeros_like(own)
    return old, torch.cat((recent, incoming), 1), own


def stream(S, seed, features, policy, callback, log, smoke):
    torch.manual_seed(seed)
    p = S["P"]
    cache = ref.fwd(S, 0, p, None)
    layers = ref.FULL
    h = cache.layers[layers[0]].keys.size(1)
    ref.NKVH["n"] = h
    dev = ref.DEV

    def empty(dtype=torch.float32):
        return {li: torch.empty(h, 0, device=dev, dtype=dtype) for li in layers}

    ids, old, recent = empty(torch.long), empty(), empty()

    spans = S["spans"]
    store = layers[: len(layers) // 2]
    start = 0
    evicted = False
    # Only the reference carries the diagnostic scores. Token IDs are absolute
    # positions along the last axis. Eligibility is the exit second (-1 if recent).
    if log is not None:
        n = spans[-1][1]
        lag = torch.zeros(2, 1025, device=dev, dtype=torch.float64)
        trace = torch.zeros(2, len(store), h, n, device=dev)
        exits = np.full(n, -1, dtype=np.int32)
        birth = torch.zeros(n, dtype=torch.long, device=dev)
        for k, (a, b) in enumerate(spans):
            birth[a:b] = k
    for k, (a, b) in enumerate(spans):
        S["VC"][k] = features[k].to(dev)
        ref.CAP.update(on=policy != "full", H={})
        cache = ref.fwd(S, a, b, cache, [k])
        ref.CAP["on"] = False
        S["VC"].pop(k)
        if policy == "full":
            callback(cache, k)
            continue
        previous_start = start
        left = spans[start][0]
        while start < k and b - spans[start][0] > 1024:
            start += 1
        cut = spans[start][0]
        nf = cut - left
        budget = 2 * max(0, min(8192, b) - p - (b - cut))
        age = None
        if log is not None:
            age = k - birth[left:a]
        elif policy in ("w1", "w4"):
            age = (
                torch.cat(
                    [
                        torch.full((y - x,), k - i, device=dev)
                        for i, (x, y) in enumerate(
                            spans[previous_start:k], previous_start
                        )
                    ]
                )
                if a > left
                else None
            )
        for j, li in enumerate(layers):
            layer = cache.layers[li]
            no = ids[li].size(1)
            assert layer.keys.size(2) == p + no + b - left
            if li in store:
                if policy in ("rand", "recent"):
                    score = (
                        torch.rand(h, nf, device=dev)
                        if policy == "rand"
                        else torch.arange(left, cut, device=dev).expand(h, -1).float()
                    )
                else:
                    q = ref.queries(ref.CAP["H"], li, S["pos"][:, :, a:b], n=128)
                    att = ref.att_(q, layer.keys)
                    old[li], recent[li], current = update(
                        policy,
                        old[li],
                        recent[li],
                        att,
                        age,
                        p,
                        lag if log is not None else None,
                    )
                    del att
                    if log is not None:
                        trace[0, j, :, a:b] = current
                        trace[1, j, :, left:cut] = recent[li][:, :nf]
                        exits[left:cut] = k
                    score = recent[li][:, :nf]
                    recent[li] = recent[li][:, nf:]
                candidates = torch.cat(
                    (ids[li], torch.arange(left, cut, device=dev).expand(h, -1)), 1
                )
                scores = torch.cat((old[li], score), 1)
                cap = min(budget, candidates.size(1))
                if cap < candidates.size(1):
                    evicted = True
                    keep = scores.topk(cap, dim=1).indices.sort(1).values
                else:
                    keep = torch.arange(cap, device=dev).expand(h, -1)
                ids[li] = candidates.gather(1, keep)
                old[li] = scores.gather(1, keep)
                if smoke and policy in ("base", "inclusive"):
                    assert torch.equal(old[li], trace[1, j].gather(1, ids[li]))
                if smoke and not evicted:
                    assert torch.equal(
                        ids[li], torch.arange(p, cut, device=dev).expand(h, -1)
                    )
                if cap == candidates.size(1):
                    continue
            else:
                if not nf:
                    continue
                keep = ids[li]
            cols = torch.cat(
                (
                    torch.arange(p, device=dev).expand(h, -1),
                    p + keep,
                    torch.arange(p + no + nf, layer.keys.size(2), device=dev).expand(
                        h, -1
                    ),
                ),
                1,
            )
            for attr in ("keys", "values"):
                x = getattr(layer, attr)
                setattr(
                    layer,
                    attr,
                    x.gather(2, cols[None, :, :, None].expand(-1, -1, -1, x.size(3))),
                )
        assert sum(cache.layers[li].keys.size(2) for li in layers) <= len(layers) * 8192
        callback(cache, k)
    if policy != "full":
        if log is not None:
            log.update(
                lag_mass_count=lag.cpu().numpy(),
                scores=trace.cpu().numpy(),
                exit_second=exits,
                birth=birth.cpu().numpy(),
                spans=np.array(spans),
                layers=np.array(store),
                prefix=p,
            )
        return cache, torch.stack([ids[i] for i in store]).int().cpu().numpy(), evicted
    return cache, None, False


def read(cache, S, k, questions, orders):
    mp = ref.maxpos(S, k)
    result = []
    for question in questions:
        logits = []
        for shift in range(orders):
            options = question["options"]
            x = dict(question, options=options[shift:] + options[:shift])
            sid = ref.suffix(x, ref.post_q)
            lg = ref.qpass(cache, mp, sid, None, None, lens=False, scorer=ref.lscore)[0]
            assert lg.numel() == 4 and torch.isfinite(lg).all()
            logits.append(lg.tolist())
        result.append(dict(id=question["id"], gt=question["gt"], logits=logits))
    return result


def identical(a, b):
    for li in ref.FULL:
        for attr in ("keys", "values"):
            assert torch.equal(
                getattr(a.layers[li], attr), getattr(b.layers[li], attr)
            ), (li, attr)
    for li in ref.LIN:
        for attr in ("recurrent_states", "conv_states"):
            assert torch.equal(
                getattr(a.layers[li], attr), getattr(b.layers[li], attr)
            ), (li, attr)


@torch.no_grad()
def evaluate(args, key, target):
    smoke = args.stage == "smoke"
    screen = args.job == 9
    short = args.stage == "read"
    if screen:
        spec, frames = frame_pairs(
            key,
            0 if short else 180 if smoke else 1800,
            args.blank,
            reverse=getattr(args, "reverse", False),
        )
        seed = spec["seed"]
        questions = [dict(q, id=5 * key + i) for i, q in enumerate(spec["questions"])]
        delays = [0] if short else [60, 180] if smoke else [60, 300, 900, 1800]
        checkpoints = {7 + d: d for d in delays}
        policies = (
            ("full",)
            if short
            else (("base", "arrival") if getattr(args, "reverse", False) else SCREEN)
        )
    else:
        video = ref.Vid(key)
        frames = video.frames(list(range(min(180, video.nC) if smoke else video.nC)))
        seed = int(json.loads(Path(paths.SEED_INDEX).read_text())[key])
        questions = [
            ref.QALL[i] for i in sorted(ref.QALL) if ref.QALL[i]["video_rel"] == key
        ]
        if smoke:
            questions = questions[:3]
        checkpoints = {len(frames) // 2 - 1: "end"}
        policies = WINDOWS
        if args.job == 13:
            policies = ("base", "inclusive") if smoke else ("inclusive",)
    n = len(frames) // 2
    inp = ref.build_inp(frames, list(range(n)), n)
    del frames
    S = ref.build_gpu(inp)
    S["ks"] = inp["ks"]
    features = ref.vision_all(S)
    assert len(S["spans"]) == n
    stats = dict(
        key=key,
        seed=seed,
        chunks=n,
        policies={},
        revision=os.environ["REV"],
        gpu=torch.cuda.get_device_name(),
        job=os.getenv("SLURM_JOB_ID"),
        model=os.environ["MEMC_MODEL"],
        kernel=str(ref.model.config._attn_implementation),
        stage=args.stage,
    )
    if screen and getattr(args, "reverse", False):
        stats["activity"] = spec["activity"]
        stats["reversed_activity"] = True
    if args.job == 13:
        stats["protocol"] = args.protocol
    trace = {}
    for policy in policies:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.monotonic()
        answers = {}

        def probe(c, k):
            if k in checkpoints:
                answers[checkpoints[k]] = read(c, S, k, questions, 1 if screen else 4)

        diagnostic = {} if smoke and policy == "inclusive" else None
        cache, kept, evicted = stream(
            S,
            seed,
            features,
            policy,
            probe,
            trace if policy == "base" and (smoke or not screen) else diagnostic,
            smoke,
        )
        if diagnostic is not None:
            # Through the first eviction the two streams have identical input KV.
            # Independently check own + future for every token already scored.
            first = next(i for i, (_, b) in enumerate(S["spans"]) if b > 8192)
            mask = (trace["exit_second"] >= 0) & (trace["exit_second"] <= first)
            own, future = trace["scores"]
            assert (
                mask.any()
                and np.any(own[..., mask] > 0)
                and np.any(future[..., mask] > 0)
            )
            np.testing.assert_allclose(
                diagnostic["scores"][1][..., mask],
                (own + future)[..., mask],
                rtol=1e-5,
                atol=1e-7,
            )
            trace["inclusive_scores"] = diagnostic["scores"]
            print("INCLUSIVE_CHECK", key, first, int(mask.sum()), flush=True)
        if policy != "full":
            assert evicted
            trace[policy + "_ids"] = kept
        torch.cuda.synchronize()
        stats["policies"][policy] = dict(
            answers=answers,
            seconds=time.monotonic() - start,
            peak_gb=torch.cuda.max_memory_allocated() / 1e9,
        )
        if smoke and policy == "base":
            # No intermediate questions in reference: catches state contamination.
            baseline, _, _ = ref.stream100(
                S, seed, features, [min(8192, b) for _, b in S["spans"]], [0] * n
            )
            identical(cache, baseline)
            assert (
                read(baseline, S, n - 1, questions, 1 if screen else 4)
                == answers[checkpoints[n - 1]]
            )
            del baseline
        if smoke and policy == "full":
            clean, _, _ = stream(
                S, seed, features, policy, lambda c, k: None, None, False
            )
            identical(cache, clean)
            del clean
        del cache
        print("DONE", key, policy, stats["policies"][policy]["seconds"], flush=True)
    if not screen:
        if smoke:

            def overlap(ids):
                values = [
                    np.isin(a, b).mean()
                    for a, b in zip(
                        ids.reshape(-1, ids.shape[-1]),
                        trace["base_ids"].reshape(-1, ids.shape[-1]),
                    )
                ]
                return float(np.mean(values))

            stats["overlap"] = {p: overlap(trace[p + "_ids"]) for p in policies}
        if args.job == 13 and not smoke:
            trace.update(spans=np.array(S["spans"]), prefix=S["P"])
        tmp = target.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, **trace)
        tmp.replace(target.with_suffix(".npz"))
    tmp = target.with_suffix(".tmp")
    tmp.write_text(json.dumps(stats, allow_nan=False))
    tmp.replace(target)
    print("PASS", target, flush=True)


def protocol():
    return dict(
        revision=os.environ["REV"],
        model=os.environ["MEMC_MODEL"],
        **{
            k: hashlib.sha256(Path(v).read_bytes()).hexdigest()
            for k, v in (
                ("config", Path(os.environ["MEMC_MODEL"]) / "config.json"),
                ("questions", paths.LVB_QFILE),
                ("seeds", paths.SEED_INDEX),
            )
        },
    )


def main():
    global ref
    ap = argparse.ArgumentParser()
    ap.add_argument("job", type=int, choices=[4, 9, 13])
    ap.add_argument("stage", choices=["smoke", "main", "read", "pilot"])
    ap.add_argument("part", type=int)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--blank", action="store_true")
    args = ap.parse_args()
    assert not args.blank or args.stage == "read"
    sys.argv = sys.argv[:1]
    sys.path.insert(0, paths.OVO)
    import m100lib as ref

    assert ref.FULL == [3, 7, 11, 15, 19, 23, 27, 31] and ref.FACL == [2] * 4 + [0] * 4
    if args.job == 13:
        assert ref.model.config.text_config.hidden_size == 4096
        args.protocol = protocol()
        marker = args.out / "job13" / "passed.json"
        if args.stage == "main":
            assert (
                marker.is_file() and json.loads(marker.read_text()) == args.protocol
            ), "Job 13 requires a successful smoke on this revision, model and dataset"
    if args.job in (4, 13):
        assert args.stage in ("smoke", "main")
        lengths = {}
        for x in ref.QALL.values():
            v = x["video_rel"]
            lengths[v] = max(lengths.get(v, 0), ref.nvis(x["realtime"]))
        assert len(lengths) == 103 and len(ref.QALL) == 1549
        keys = sorted(lengths, key=lambda v: (lengths[v], v))
        parts = (
            [[keys[51]] if args.job == 13 else [keys[i] for i in (0, 51, 102)]]
            if args.stage == "smoke"
            else [keys[i::32] for i in range(32)]
        )
    else:
        parts = {
            "read": [[30, 31, 32, 33]],
            "smoke": [[30]],
            "pilot": [[33]],
            "main": [[i] for i in range(30)],
        }[args.stage]
    assert 0 <= args.part < len(parts)
    folder = (
        args.out / f"job{args.job}" / (args.stage + ("-blank" if args.blank else ""))
    )
    folder.mkdir(parents=True, exist_ok=True)
    for key in parts[args.part]:
        target = folder / f"{key}.json"
        if target.exists() and (args.job == 9 or target.with_suffix(".npz").exists()):
            saved = json.loads(target.read_text())
            assert saved["revision"] == os.environ["REV"]
            if args.job == 13:
                assert saved["protocol"] == args.protocol and saved["key"] == key
                assert saved["stage"] == args.stage
                assert set(saved["policies"]) == (
                    {"inclusive", "base"} if args.stage == "smoke" else {"inclusive"}
                )
            print("RESUME", target)
            continue
        evaluate(args, key, target)
    if args.job == 13 and args.stage == "smoke":
        tmp = marker.with_suffix(".tmp")
        tmp.write_text(json.dumps(args.protocol))
        tmp.replace(marker)
    print("ALL_DONE", args.job, args.stage, args.part)


if __name__ == "__main__":
    main()
