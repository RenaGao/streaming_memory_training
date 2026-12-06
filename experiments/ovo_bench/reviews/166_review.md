# ovo-166 / T009 — independent code review (AGENTS.md §4.4)

Reviewer: Claude (independent session; did not write m166.py / an166.py). Date: 2026-12-06. Read-only review of `dev` at 559699e:
no code edited, no jobs, no Spartan access. Brief: `tasks/T009_review_brief.md`. The 20-video run (job 36210037) was already
running when this review was written, so each finding says whether it affects the **logs** (would need a GPU rerun) or only the
**analysis** (`an166.py`, CPU, can be fixed and rerun on the same logs).

**Short answer: no finding makes the logs of 36210037 wrong. No rerun is needed.** The findings that matter are all in `an166.py`.
One finding (F1) is about what the log *can* support: the near-copy group can only be approximated from what was logged.

## Findings

| # | file:line | What is wrong | Concrete case where it gives a wrong log or decision | Severity |
|---|---|---|---|---|
| F1 | an166.py:72-74, 138-140 | The "group of near copies" is not symmetric. `dup` counts earlier copies (`N9`, from the recent window at arrival) plus later tokens whose *best* match is this token (`indeg`), but the group score `G_` adds only the U of those later best-match tokens. Earlier copies are counted in the copy bin but are never in the group. | Static shot, one frame cell, 10 near-identical copies over 5 s, each with own score 0.3× median. True group sum ≈ 3× median; the code gives each token U + U(next copy) ≈ 0.6×. Rule 4 ("group ≥ 0.8×") then reads "no strong splitting → fade per token" when splitting is in fact strong. | fix before the report (analysis only). The log holds only best match + counts, not the copy sets, so the fix is an approximation: e.g. connected components of the `MC > 0.9` best-match links, limited to tokens whose life overlaps. State this limit in the report. Exact groups would need a new log (not worth a rerun unless rule 4 is borderline). |
| F2 | an166.py:138 | "Own score of tokens with ≥ 3 near copies" is computed as the median of the two bin medians (d3_5, d6p) per unit, not the median over tokens with ≥ 3 copies. The two bins are weighted equally regardless of size. | Unit with 5,000 tokens in d3_5 at 0.7× and 20 tokens in d6p at 0.1× → code 0.4× (< 0.5, "splitting"); token median ≈ 0.7× (no splitting). Same for `g3`. | fix before the report |
| F3 | an166.py:155-157 | Per-head timescale: T012 §2 asks for IQR ≥ 2 s "across (layer, head) units"; the code takes the IQR over (video, layer, KV head) rows, so differences between videos count as differences between heads. | Every head has the same X within a video but X varies 4→8 s across videos → IQR ≥ 2, per-head rule wrongly selected. Compute per (layer, head) the median X over videos, then the IQR (or the IQR within each video). | fix before the report |
| F4 | an166.py:111-120, 142-145 | Surprise-peak rule uses only KV head 0 (`if h == 0`), so "≥ half the units" is over 60 (video, layer) units, while the ticket defines a unit as (video, layer, KV head) = 120. | Head 1 behaves differently from head 0 → the decision ignores half the data. Either run it per head or write "first KV head only" into the rule text before reading results. | fix before the report (or amend rule text now, before looking) |
| F5 | an166.py:126-127 | Rule 1 says recovery "in ≤ 30% of cases"; code takes the median over units of each unit's recovery share (units with few runs weigh as much as units with many). | Median of unit rates 0.29 while pooled rate over all runs is 0.35 → k passes by the code, fails by the text. Print both; decide by the one the text names (pooled), or amend the text. | minor |
| F6 | an166.py:107-108 | "Other content" candidate in T012 is "never closes (full life), same-cell attention left out". Logs stop at the recent-window exit, so the code tests U − SC within the window only. | Not a bug in the code, but the printed candidate is not the T012 rule; its overlap says nothing about full-life scoring. Label it "same-cell removed, window only" in the report. | minor (labelling) |
| F7 | m166.py:15, 118-119 | Docstring says `DROP = -1` for "never stored"; in fact a token that is dropped at its own exit (capacity 0 or low score) gets `DROP = ext` (exit chunk). −1 means only "still stored at the end" or "never left the recent window". | Anyone reading `DROP == -1` as "never stored" miscounts. an166 does not use DROP, so no decision is affected. | minor (docstring) |
| F8 | m166.py:87-90 | Near-copy search (`MC`/`N9`/`N8`/`BM`) compares with tokens already in the recent window *before* the current chunk; copies inside the same chunk (e.g. uniform sky cells of one frame) are not counted, and `BM` can point to a text (timestamp) token. | A flat-colour frame: all its cells compete for attention but count 0 copies among themselves. Affects only rule 4's meaning of "copy" (cross-time copies); state it in the report. | minor (limit, not a bug) |
| F9 | m166.py:57, an166.py:72 | `MC` stored as float16, `N9` computed from float32 `sim > 0.9`. | A cosine of 0.90012 counts in N9 but rounds to 0.8999 in MC and drops out of `m9`. Affects a handful of tokens. | minor |
| F10 | m166.py:154-162 | The smoke CHECK is printed and stored in the json (`smoke.pass`) but does not stop the run. In the full run it repeats on the first video of part 0. | If part 0's check failed, the other parts would still write logs. Read `results/r166/<first video of part 0>.json` → `smoke.pass` before the report. | minor (procedure) |

Edge notes, no action: `alive` (an166.py:113) drops tokens still alive at the last chunk (clamp to nC−1); `spearman` breaks ties by order,
not average rank; the shifted-peak control uses one shift for all peaks of a video (fine, LVBench videos are ≫ 60 s).

## Item 1 — `stream166` vs `m164.stream150(ret='score')`: every difference

| Difference | Can it change what is stored? |
|---|---|
| `torch.cuda.synchronize()` / timer lines and `TT.append` removed | No (no numerics). |
| `pchk`, `LIN`, `dch`, `Sb`, and all `ret` branches (deltas, decay, rescore, arrival, WIN, age/decay/sum store update, rand/recent/deltas `newsc`, age/shared rank, `bsel`) removed | No: with `ret='score'` none of them runs; `newsc = ruse[j][:, :nf]` and `rank = cscr` are what remain, same as m166:104 and :115. No random draws in the removed branches for `score` (`torch.rand` only in `rand`). |
| `queries(...)` → `queries_sel(...)` (m166:72) | No: same code, same single `torch.randperm` call, same `n=128`; also returns `sel`. See item 2. |
| Logging block inside `if nprev` (m166:81-89), `KB` cat (90), `CHG` (91-94) | No: reads `a_`, `got`, `H`, `rtok`, `rchk`; writes only to `LG`, `KB`, `KPREV`, `CHG`. `got` is indexed (copy) before writing into `A`; `af` is a new tensor; `kn` is from a separate `k_proj` call on the captured input (no cache write). No random draws. |
| `ext[lv] = k`, `LG[j]['U'][:, lv] = newsc[j]`, `KB[j] = KB[j][nf:]` (105-107) | No: log tensors only; `newsc[j]` is copied into `U`, not aliased in a way the stream writes later (`ruse[j]` is reassigned by slicing, not written in place, after this point). |
| `DROP` scatter (118-119) | No: writes into the log tensor only; `ctok`, `ki` are read. |
| Return value (`log` instead of `oscr`; no `st['otok']`) and the main loop (video pick, smoke checks, save) | No effect on the stream. `nsched`, `nsec = 0`, seed `SIDX[v]`, `FBASE = m100lib.FACL` are as in m164 main (m164:253, 258). |

Confirmed in addition by the smoke result (commit af04358): `stream166_eq_stream100` true (stored keys and values bit for bit).

## Items 2–6

- **2. `queries_sel` vs `memc3.queries`.** Line-for-line identical apart from returning `sel` (uses `memc3._rope` = the same `apply_rotary_pos_emb`). `stream150` reaches `memc3.queries` through `m104lib → m100lib → m90lib → m78lib → m38lib → from memc3 import *`; no module in the chain redefines `queries`. Both call with `n=128` (the 64 default is not used). With chunks of ~100–112 tokens, `randperm(L)[:128]` takes every token of the chunk, in random order.
- **3. `keys_pre`.** `CAP['H'][li]` is the post-input-layernorm input to `self_attn` (memc.py:43-45), so `k_proj` → `view(L, NKV, head_dim)` → `k_norm` is the key before RoPE, laid out (token, KV head, dim) as the cache's KV heads; the query-head grouping in `got`/`SC`/`RF` (`view(NKV, G, ·)`) matches `att_`'s `repeat_interleave` (head h → KV head h // G). Unit length via `Fn.normalize`. Correct.
- **4. Logged arrays.** Age = `k − rchk` = chunks since arrival; own-chunk attention is not counted (same as the score); the token's last counted age is its exit chunk (score added at chunk k, then the exit at chunk k), so `life = ext − arr` ages are logged and `ΣA = U` exactly — matches the smoke `A_sum_eq_U_maxrel`. Ages cannot exceed 16: frames are sized to 98–112 visual tokens per chunk (m38lib `dims`), so the 1,024-token window holds ≤ 10 earlier chunks for every video, not only the smoke one. `EV = G · n_queries / N_keys` with `N_keys` = all columns the softmax runs over (prefix + store + window + current chunk) — the same entries. `RF`: per query row, weights < 0.5 / N_keys zeroed, row renormalised — REFOCUS as described. All attention arrays float32. One spatial grid per chunk (2 frames merged by the temporal patch), so `cell` is a frame-grid position and `CHG`'s same-cell comparison is valid.
- **5. an166 rules.** Rules 2 (IQR + within-chunk share), 3 (top-half < 0.9), 6 (REFOCUS), the T012 candidate rule (`ov < 0.9 and vs_rand < 0.9`, random-length control = lengths shuffled across tokens, capped at life) and the T004 grid (≥ 0.95 → may drop; 16 s not simulated) match their text. Rules 1, 4, 5 and per-head deviate: F1–F5.
- **6. SLURM.** Defaults unchanged for punim2888 (`${VAR:-default}`); `SMT_PYTHONPATH` uses `${…-…}` so an empty value is honoured, as the comment says; `B`/`MS` follow `SMT_ROOT` (m90lib:12, m38lib:9), so outputs land in the punim0478 checkout. Resume: skip if both `.npz` and `.json` exist; both written `.tmp` → `os.replace`, npz first.

## Does any finding require rerunning job 36210037?
No. F1–F6 and F9 are in `an166.py` (CPU, rerun on the same logs); F7, F8 are documentation/limits; F10 is a check to read. The only
log-side limit is F1/F8 (copy identities not logged); it can be approximated from `BM`/`MC` and must be stated, not rerun.

**Verdict: ready** — the logs of 36210037 can be used; fix F1–F4 in `an166.py` (and amend rule text where chosen) before reading the decisions for the report.
