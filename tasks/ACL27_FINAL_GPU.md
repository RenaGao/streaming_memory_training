# Final GPU queue

**Job 6a is released for one diagnostic smoke only.** Claim jobs and part ranges in [#20](https://github.com/RenaGao/streaming_memory_training/issues/20) before launch. Use the revision pinned there for each job. Jobs 11 and 6a have separate revisions. Keep ongoing jobs on their current checkouts. Job numbers identify experiments. **Rank sets the order.**

| Rank | Priority | Job | Checkpoint variable | Main policies | Main parts inclusive | GPU-hours incl. smoke |
|---:|---|---|---|---|---|---:|
| 1 | P0 | 11 | QWEN_VL_MODEL · Qwen3-VL-8B-Instruct | Frozen, Recent, Random, Arrival, Sum | 0–31 | 40–80 |
| 2 | P0 | 10 | GEMMA_MODEL · Gemma 4 E4B IT | Frozen, Arrival, Sum, latest Rescore | 0–31 | 20–30 |
| 3 | P1 | 12 | QWEN_9B_MODEL · Qwen3.5-9B | DSorig only, full Video-MME | 0–39 | 35–60 |
| 4 | P1 | 6a | QWEN_4B_MODEL · Qwen3.5-4B | Frozen, Random, Arrival on one video | HOLD | ~0.17 for retry |
| 5 | P1 | 6b | QWEN_27B_MODEL · Qwen3.5-27B | Frozen, Random, Arrival | 0–31 | 60–100 |
| 6 | P2 | 9c | QWEN_9B_MODEL · Qwen3.5-9B | Frozen, Arrival on reversed activity | 0–29 | 4–8 |

- **Protect P0** (60–110 GPU-hours). Allocate workers in rank order. Once higher ranks are covered or blocked, use spare workers for P1 (another 120–195). Run P2 only with spare capacity. Cut from the bottom up if needed.
- Allow 184–313 GPU-hours for the six jobs. If measured throughput projects beyond a row's upper estimate, pause that row and report elapsed time and completed parts. Leave other jobs running.
- **[Job 8 is complete](https://github.com/RenaGao/streaming_memory_training/issues/20#issuecomment-8117409914).** All 40 main parts and calibration outputs have returned. No H3 reruns.

## Prepare each worker

Use a clean checkout of the pinned revision with the existing [Job 1 environment and staged files](GPU_HANDOFF_2026-12-23.md). One visible CUDA GPU per process. Use Python 3.10+, CUDA PyTorch, Transformers 5.5.4, matching FlashAttention 2, accelerate, decord and the existing Qwen3.5 kernels. Use full local checkpoints with processor and chat template files. Plan for 120 GB host RAM or more and preferably 80 GB VRAM per worker. Reserve a 96 GB H20 or equivalent for 6b. Confirm fit at smoke.

- Keep `experiments/ovo_bench/data/lvb_full_stream.jsonl` and `experiments/ovo_bench/r47_seed_index.json` staged in this checkout. Some shared imports need LVBench even on other jobs. LVBench covers 103 videos and 1,549 questions.
- For 12 also stage the existing no-subtitle `experiments/ovo_bench/data/videomme/vmme_stream.jsonl` with 900 videos and 2,700 questions. Use the same absolute media paths on all workers.
- For 9c use the bundled screens.zip. No recordings are required.
- Set one shared output root and the relevant checkpoint variable from the table. Run from the repository root.

## Job 6a · diagnostic only

Use one free H20 96 GB with the same 4B checkpoint, data, environment and shared output root as the failed smoke. In a separate clean checkout of the 6a revision pinned in #20, run once.

```bash
bash scripts/acl27/run_final.sh 6a smoke 0
```

**Stop after this command even on GPU_DONE.** The runner writes no 6a main marker and rejects main parts. Preserve the earlier failure log. Return the new log and `$ACL_OUTPUT/<revision>/job6a/smoke/iA_69g87Ilw.json` even if the archive check exits 1. If the process fails before saving, return the log and any partial files. Do not retry automatically.

The JSON stores Frozen under `control`, with Random and Arrival under `policies.rand` and `policies.arrival`. Each `answers.end` row contains ID, gold index, raw logits for four orders and `predictions`. The zero-based `displayed` and `original` arrays give choices before and after undoing each option rotation. The scalar `archive_choice` uses the original order rounded to four decimals before argmax, matching ovo-115.

## Other jobs · one smoke per job, then one invocation per main part

Example for rank 1, with paths adjusted for the cluster.

```bash
export ACL_OUTPUT=/absolute/shared/acl27-final
export QWEN_VL_MODEL=/absolute/models/Qwen3-VL-8B-Instruct
bash scripts/acl27/run_final.sh 11 smoke 0
```

Proceed for that job only after exit 0 and **GPU_DONE**. The launcher checks the smoke marker against the revision, configuration and question set. Each job has its own gate. Submit the indicated range once as an array, or run parts individually. For example, inside the Job 11 array worker with indices 0–31 use

```bash
bash scripts/acl27/run_final.sh 11 main "${SLURM_ARRAY_TASK_ID}"
```

Use these commands only for jobs released for main execution. Exclude 6a. For a single worker without Slurm use a loop such as `for p in {0..31}; do bash scripts/acl27/run_final.sh 11 main "$p" || break; done`. Never run the loop and array on the same parts.

| Job | Automatic smoke check |
|---|---|
| 11 | Require bitwise native chunked KV agreement, FP32 SDPA prefill relative L2 < 0.0001 and BF16 prefill relative L2 < 0.15 before eviction. Use a 96 GB H20 for smoke to accommodate the temporary FP32 decoder copy. Main stays BF16 FlashAttention 2. |
| 10 | Check native Gemma cache against the archived Frozen implementation. |
| 12 | Compare the base control with the reference and check DSorig eviction. |
| 6a | Run the shortest full video and check original-order Frozen choices against ovo-115. Return JSON and log on either outcome. Main is held. |
| 6b | Check the 16 full-attention layers, allocation and reference cache. |
| 9c | Exercise both policies on held-out session 33. |

**On failure** stop the affected job and return the log and partial files. Keep the model, precision, cache size and policies unchanged. After scheduler interruption, resume the same part at the same revision and paths. Completed JSON files are validated and skipped.

**Return** the entire `$ACL_OUTPUT/<git-sha>/` tree, including logs, smoke markers, main JSON and Job 12 raw files. Report job, parts, GPU type, elapsed GPU-hours and any failures in #20. Exclude weights and credentials. The paper team handles scoring and analysis.
