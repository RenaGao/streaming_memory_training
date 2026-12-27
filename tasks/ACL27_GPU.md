# GPU handoff for Jobs 4, 9 and 8

**Historical instructions.** Jobs 4 and 9 have returned. Job 8 follows its [existing release](https://github.com/RenaGao/streaming_memory_training/issues/20#issuecomment-8113447636). For all new jobs use the [final GPU queue](ACL27_FINAL_GPU.md).

Use the commit and stage release in [#20](https://github.com/RenaGao/streaming_memory_training/issues/20). **One worker per part, one GPU per worker.** Only one team should claim a given part. Jobs 1–3 have already returned results.

## First GPU runs

Run these in the pinned repository root with the environment for that model active. Prioritise Job 4. If the required model or hardware is unavailable, skip that line and report the blocker. Each row is independent except that Job 9 read follows a successful Job 9 smoke.

| Order | GPU command | What runs | Estimated GPU-hours |
|---|---|---|---:|
| 1 | `bash scripts/acl27/run.sh 4 smoke` | Three 180-second prefixes, shortest, median and longest LVBench videos. All six policies, three questions at most per video. | 1–2 |
| 2 | `bash scripts/acl27/run.sh 9 smoke` | One held-out session, five policies, two intermediate reads, state checks | Within 1–3 for all Job 9 pilot stages |
| 3 | `bash scripts/acl27/run.sh 9 read` | Immediate Full KV and blank controls on four held-out displays, 20 questions each | Included above |
| 4 | `bash scripts/acl27/run.sh 8 smoke` | One five-chunk H3 run with frozen scores and eviction checks | 1–2 |

**Stop after these runs and return the files.** Exit zero and a final `GPU_DONE` line indicate script completion. If a process fails, return its log and stop that job. Do not edit code or silently substitute a model, policy or environment. The team reviews results and releases each further stage in #20.

## Environment

Use the existing local Qwen3.5-9B weights and [Job 1 environment and data layout, §2](GPU_HANDOFF_2026-12-23.md). The launcher sets the code paths. Point `SMT_ROOT` at the pinned checkout with the local data, not an unrelated clone. Keep one output root on shared storage across restarts.

```bash
export SMT_ROOT="$PWD" ACL_OUTPUT="/absolute/shared/output/acl27"
export MEMC_MODEL="/absolute/path/to/Qwen3.5-9B"
```

- Job 4 uses all 103 videos, the installed questions and seed index. Allow 120 GB host RAM and at least 40 GB VRAM per process. The benchmark smoke reads only the first 180 seconds, so its answers are diagnostic.
- Job 9 needs the existing Job 1 question file for library initialisation, but uses only the bundled [screen archive](../scripts/acl27/screens.zip) for inference. Prefer an 80 GB GPU for the Full KV reference and the same host RAM as Job 4. No browser or recording is needed.
- Job 8 uses a **separate environment**. Prefer H20 96 GB or A100/H100 80 GB with 192 GB host RAM for block offload. These are planning estimates. The short Full KV reference has a different memory requirement. Its failure must not trigger a lower budget or a rerun of bounded policies.

For Job 8 only, the following reproduces the intended setup on a connected staging host. Skip if already staged. The model path must contain the Diffusers modular index. Never include weights or credentials in returned outputs.

```bash
# Fresh Python 3.11 environment, CUDA 12.8-compatible driver
python -m pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install transformers==5.5.4 accelerate==1.13.0 'safetensors>=0.8.0' pillow numpy sentencepiece einops scipy ftfy \
  'diffusers @ git+https://github.com/huggingface/diffusers.git@0fe91f0368fa636e43701120873fd4270a2e0915'
export H3_CODE=/absolute/path/to/h3-stream-kv H3_MODEL=/absolute/path/to/MiniMax-H3
git clone https://github.com/cklxx/h3-stream-kv.git "$H3_CODE"
git -C "$H3_CODE" checkout --detach 6e8436a70b7f83a4191d4986a8f404b1ad7cb0fc
hf download MiniMaxAI/MiniMax-H3 --revision 12253298adb81e36757eabebb81d2ba1c0cc70cc --local-dir "$H3_MODEL" \
  --include 'modular_model_index.json' 'model_index.json' 'text_encoder/*' 'processor/*' 'tokenizer/*' 'transformer/*' 'vae/*' 'audio_vae/*' 'scheduler/*' 'audio_scheduler/*'
```

Export the same absolute paths in the GPU shell. H3 prompts and seeds are in the runner. There is no separate prompt-writing task.

## Subsequent GPU runs, only when released in #20

Use a zero-based part number in place of P. Under SLURM the wrapper reads `SLURM_ARRAY_TASK_ID` when P is omitted. Each array element runs **one** command. A retry skips complete items under the same commit and stage. Never run duplicate writers for one part.

| Command | Parts inclusive | GPU-hours across parts | Contents |
|---|---|---:|---|
| `bash scripts/acl27/run.sh 4 main P` | 0–31 | 45–60 | All six variants together per video, 103 videos in total. Includes 4b and 4c. |
| `bash scripts/acl27/run.sh 9 pilot` | 0 | Included in pilot | One 30-minute rehearsal on held-out inputs |
| `bash scripts/acl27/run.sh 9 main P` | 0–29 | 5–10 | Five policies per session, four checkpoints, 3,000 answers in total |
| `bash scripts/acl27/run.sh 8 pilot P` | 0–7 | 2–4 | Two prompts × four policies, six chunks |
| `bash scripts/acl27/run.sh 8 reference P` | 0–1 | 3–8 | Same calibration prompts with Full KV |
| `H3_CHUNKS=N bash scripts/acl27/run.sh 8 main P` | 0–39 | 8–20 | Use the single length N released in #20. Five pairs × two conditions × four policies. |

## Return after each stage

Each worker writes to `$ACL_OUTPUT/<commit>/`. Keep the relative paths under `logs/`, `job4/`, `job9/` and `job8/`. Job 4 needs both JSON and NPZ, Job 9 needs JSON including the blank control, and Job 8 needs run metadata, PNG frames and any saved latents. Large outputs stay on shared storage. Provide an access-controlled path or transfer link to the team, not a Git commit with large binaries.

Post only the job, stage, parts, commit, GPU type, scheduler IDs, GPU-hours, exit status, log and output location in #20. Redact private paths or credentials as needed. No analysis, manual grading, implementation or paper work is requested.
