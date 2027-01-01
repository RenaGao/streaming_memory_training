"""Job 8: exploratory video generation with MiniMax-H3. One GPU per process. Needs the h3_stream_kv package (streaming cache for MiniMax-H3), which is not
part of this repository; set H3_CODE to its checkout and, optionally, H3_COMMIT to check its revision."""

import argparse
import dataclasses
import json
import os
import random
import subprocess
import tempfile
from pathlib import Path
from unittest.mock import patch

import torch
from h3_stream_kv import EvictionConfig, H3HistoryKVCache

UPSTREAM = os.environ.get("H3_COMMIT", "")
POLICIES = ("recent", "random", "decay", "frozen")
# noun, two properties for blinded scoring
SUBJECTS = [
    ("bicycle", "red", "a white front basket"),
    ("suitcase", "blue", "a yellow luggage tag"),
    ("toy truck", "orange", "a black crane"),
    ("teapot", "green", "a gold lid"),
    ("backpack", "purple", "a pink star patch"),
    ("umbrella", "yellow", "a red handle"),
    ("watering can", "turquoise", "a white flower decal"),
]


def plan(stage, chunks):
    if stage == "main":
        if not 12 <= chunks <= 16:
            raise ValueError("Set the agreed 12–16 chunk length")
        return [
            (i, mode, p, chunks)
            for i in range(5)
            for mode in ("continuous", "return")
            for p in POLICIES
        ]
    if stage == "smoke":
        return [(5, "return", "frozen", 5)]
    policies = ("full",) if stage == "reference" else POLICIES
    return [(i, "return", p, 6) for i in (5, 6) for p in policies]


def storyboard(i, mode, length):
    noun, colour, detail = SUBJECTS[i]
    start = "A wide cinematic view of an empty sunny courtyard with a brick archway."
    intro = f"The camera reveals a {colour} {noun} with {detail} by the archway. Clear close view."
    middle = (
        f"Slowly circle the same {noun}, keeping it clearly in view."
        if mode == "continuous"
        else "Cut to a distant garden. Only flowers and trees fill the frame as the camera moves."
    )
    last = f"Back in the courtyard, show the same {noun} by the archway in a clear close view."
    return (
        [start, intro, intro] + [middle] * (length - 4) + [last]
        if length >= 4
        else [start, intro, middle]
    )


def cut_chunks(mode, length):
    return (3, length - 1) if mode == "return" and length >= 4 else ()


def config(policy):
    algo = {"full": "full_kv", "recent": "recent"}.get(policy, "visual_shared")
    return EvictionConfig(
        algo=algo,
        budget_frames=18,
        recent_frames=12,
        anchor_frames=1,
        cov_frac=0.0,
        vnorm_pow=0.0 if policy == "random" else 1.0,
    )


def cache_type(policy, seed, trace):
    class Cache(H3HistoryKVCache):
        def __post_init__(self):
            super().__post_init__()
            self.closed = 0
            self.probes = [0] * self.num_layers
            self.previous = None

        def add_layer_scores(self, layer_idx, delta_scores):
            self.probes[layer_idx] += 1
            if policy == "frozen":
                # closed is the retained prefix after the preceding decision.
                # All probes in this denoising chunk vote for the new suffix.
                delta_scores = delta_scores.clone()
                delta_scores[: self.closed] = 0
            super().add_layer_scores(layer_idx, delta_scores)

        def decay_scores(self, factor=0.85):
            if policy == "decay":
                assert factor == 0.85
                super().decay_scores(factor)

        def evict_if_needed(self):
            before = list(self.frame_ids)
            assert len(before) == len(set(before)) and before == sorted(before)
            if policy in ("decay", "frozen"):
                assert min(self.probes) > 0 and min(self.probes) == max(self.probes)
                assert self.seq_len > self.closed
                scores = torch.stack(self.attn_scores)
                assert (
                    torch.isfinite(scores).all() and scores[:, self.closed :].sum() > 0
                )
                if policy == "frozen" and self.previous is not None:
                    assert torch.equal(
                        self.previous, scores[:, : self.closed]
                    ), "frozen scores changed"
            if policy == "random":
                # Independent of denoising RNG, stable across repeated competitions.
                priority = [random.Random(f"{seed}/{fid}").random() for fid in before]
                rank = torch.tensor(
                    priority, device=self.store_device
                ).repeat_interleave(self.tokens_per_frame)
                for score in self.attn_scores:
                    score.copy_(rank)
            decision = super().evict_if_needed()
            self.closed = self.seq_len
            if policy != "full":
                assert len(self.frame_ids) == min(18, len(before))
                tail = 18 if policy == "recent" else 12
                assert self.frame_ids[-tail:] == before[-tail:]
                if policy != "recent":
                    assert self.frame_ids[0] == before[0]
            assert self.closed == len(self.frame_ids) * self.tokens_per_frame
            if policy == "frozen":
                self.previous = torch.stack(self.attn_scores).clone()
            trace.append(
                dict(input_frames=before, kept=list(self.frame_ids), probes=self.probes)
            )
            self.probes = [0] * self.num_layers
            return decision

    return Cache


def run(args):
    import h3_stream_kv.pipeline as pipe

    root = Path(pipe.__file__).resolve().parents[1]
    assert not UPSTREAM or (
        subprocess.check_output(
            ["git", "-C", root, "rev-parse", "HEAD"], text=True
        ).strip()
        == UPSTREAM
    )
    subprocess.run(
        ["git", "-C", root, "diff", "--exit-code", "HEAD", "--", "h3_stream_kv"],
        check=True,
    )
    jobs = plan(args.stage, args.chunks)
    if not 0 <= args.part < len(jobs):
        raise ValueError("part out of range")
    i, mode, policy, n = jobs[args.part]
    seed = 27000 + i
    prompts = storyboard(i, mode, n)
    target = args.out / f"job8/{args.stage}-{n}/{args.part:02}"
    if (target / "run.json").exists():
        info = json.loads((target / "run.json").read_text())
        assert info["revision"] == os.environ["REV"] and info["prompts"] == prompts
        assert info["policy"] == policy and all(
            (target / f"{j:04}.png").stat().st_size for j in range(info["frame_count"])
        )
        if args.stage in ("pilot", "reference"):
            assert (target / "latents.pt").stat().st_size
        print("RESUME", target)
        return
    target.mkdir(parents=True, exist_ok=True)
    trace = []
    with tempfile.TemporaryDirectory() as tmp:
        runner = pipe.H3StreamingRunner(
            model_root=Path(os.environ["H3_MODEL"]).resolve(),
            offload_transformer=True,
            tmp_index_dir=tmp,
        )
        enc = {p: runner.encode_prompt(p) for p in dict.fromkeys(prompts)}
        cuts = cut_chunks(mode, n)
        with patch.object(pipe, "H3HistoryKVCache", cache_type(policy, seed, trace)):
            frames, latents, metrics = runner.run_streaming(
                *enc[prompts[0]],
                width=768,
                height=448,
                num_chunks=n,
                chunk_pixel_frames=56,
                eviction_config=config(policy),
                num_inference_steps=16,
                seed=seed,
                score_step_stride=2,
                overlap_lat=0,
                chunk_prompts=[enc[p] for p in prompts],
                cut_chunks=cuts,
            )
        assert len(trace) == n - 1 and len(frames) and torch.isfinite(latents).all()
        if policy != "full":
            assert any(len(row["input_frames"]) > 18 for row in trace)
        for j, frame in enumerate(frames):
            frame.save(target / f"{j:04}.png")
        if args.stage in ("pilot", "reference"):
            torch.save(latents.detach().cpu(), target / "latents.pt")
        data = dict(
            stage=args.stage,
            subject=i,
            mode=mode,
            policy=policy,
            seed=seed,
            prompts=prompts,
            cut_chunks=list(cuts),
            trace=trace,
            frame_count=len(frames),
            upstream=UPSTREAM,
            peak_including_decode=torch.cuda.max_memory_allocated(),
            metrics=dataclasses.asdict(metrics),
            gpu=torch.cuda.get_device_name(),
            revision=os.environ["REV"],
            job=os.getenv("SLURM_JOB_ID"),
        )
        temp = target / "run.tmp"
        temp.write_text(json.dumps(data, allow_nan=False))
        temp.replace(target / "run.json")
        print("PASS", target, policy, len(frames))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["smoke", "pilot", "main", "reference"])
    ap.add_argument("part", type=int)
    ap.add_argument("--chunks", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    run(ap.parse_args())
