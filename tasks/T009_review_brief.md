# T009 / ovo-166 — independent code review brief (AGENTS.md §4.4)

For a reviewer who did **not** write the code. Read-only: do not edit any file except the review note you create, do not submit
jobs, do not push. Reply in English.

## Context (read first, nothing else needed)
- `AGENTS.md` §4 and §7; `tasks/T009_attention_course_check.md` (sections 0, 4, 5, 7); `tasks/T012_x_candidates_screening.md` §1–§2.
- T009 streams 20 LVBench videos through Qwen3.5-2B with the current method (base stream only, no questions) and logs, per stored
  token and per (layer, KV head), the attention it gets from later chunks at ages 1–16 s. `an166.py` turns the logs into decisions.
- Any bug here decides whether ~30 GPU-h of later runs happen, so the decisions must rest on correct logs.

## What to compare
1. `experiments/ovo_bench/m166.py` `stream166` (line ~42) against `experiments/ovo_bench/m164.py` `stream150` (line ~107) with
   `ret='score'`. Apart from the logging, the two must do the same thing: same chunking, query sampling, scoring, recent-window exit,
   top-k per (layer, KV head), drops, random number use. List every line where they differ and say whether it can change what is
   stored. Logging must be read-only (no in-place changes to tensors the stream uses, no extra random draws).
2. `m166.py` `queries_sel` (line ~29) against `experiments/memory_splice/memc3.py` `queries` (line ~61): must return the same
   queries as the copy the stream uses, plus which tokens were sampled. Note `memc3.queries` defaults to `n=64` and `queries_sel` to
   `n=128`: check which `n` `stream150` actually passes and that `stream166` matches it.
3. `keys_pre` (line ~36): pre-RoPE keys via `k_proj` + `k_norm`, unit length; check the head layout matches the KV heads used for
   selection.
4. The logged arrays (names in the ticket §4: per-age attention `A`, even share, same-cell `SC`, REFOCUS `RF` with α = 0.5, score at
   exit `U`, near-copy `MC`/`N9`/`N8`/`BM`, drop chunk; per chunk frame change `CHG`). Check: age = chunks since the token's chunk
   arrived (1 chunk = 1 s), off-by-one at the window exit, that `A` summed over ages equals `U` (what the smoke check
   `A_sum_eq_U_maxrel` tests), units (float32), and that "even share" is computed over the same entries the attention is spread over.
5. `experiments/ovo_bench/an166.py`: each printed decision against the rule written in the ticket §5 and T012 §2 (thresholds,
   direction of comparisons, "≥ half the units", the random-length control `vs_rand`, the grid overlap ≥ 0.95 rule). Flag any rule
   whose code differs from its text.
6. `m166s.slurm` / `m166.slurm`: defaults unchanged for punim2888; overrides `SMT_ROOT`, `MEMC_MODEL`, `SMT_PY`, `SMT_PYTHONPATH`
   behave as their comments say; outputs resume (one file per video, `.tmp` then `os.replace`).

## Output
Write `experiments/ovo_bench/reviews/166_review.md` (create the folder) with:
- a findings table: file:line · what is wrong · concrete case where it gives a wrong log or decision · severity
  (blocks the run / fix before the report / minor);
- a list of the differences found in item 1 and why each is harmless (or not);
- a one-line verdict: **ready for the full run** or **not ready** (with the blocking findings).
Do not fix code; the author fixes it and a smoke rerun checks the fix. Tell the human the verdict and the file path.
