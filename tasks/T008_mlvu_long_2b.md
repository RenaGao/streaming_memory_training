# T008 — MLVU, videos of 20 minutes or more, Qwen3.5-2B

Status: **Incomplete (step 1 done 2026-12-07: below the stop line, decision needed)**  (one of: In progress by <name> · Incomplete · Deleted · Done)
Priority: **High** · Category (token life cycle): **evaluation, controls and diagnosis**
Stage: **approved by Bryan 2026-12-04; step 1 (data check) not started.** Experiment id: claim at submit time (next free ovo id).
Proposer: Bryan (with Claude). Evaluation only, no training; MLVU never enters any training data.


## 0. Claim, expected result, and what each outcome means (review 2026-12-05)
**Claim.** Later-Use Memory's advantage over Random holds on a second long-video benchmark (MLVU, videos ≥ 20 min).
**Why run it.** So far it wins only on LVBench; it ties on Video-MME and OVO-Bench. AGENTS.md §8 asks for a second long benchmark.
**Expected.** Uncertain: a smaller win than LVBench is most likely; a tie like Video-MME is possible.
| Outcome | Meaning | Action |
|---|---|---|
| beats Random and DeltaS, interval excludes 0 | the advantage is about long videos, not about one benchmark | second main table |
| ≈ Random | advantage limited to LVBench | report as is; the paper scopes the claim to very long videos; look at question types (no routing) |
| CI too wide | too few videos | step 1 must count questions first: below ~500 questions or ~50 videos, stop and ask before spending GPU |

## 1. Why
Later-Use Memory clearly wins only on LVBench; on Video-MME and OVO-Bench it matches Random (paper lines 376, 478). AGENTS.md §8 asks
method claims to hold on MLVU / LongVideoBench as well; neither has been run (no ledger rows). MLVU is the benchmark the closest
streaming-memory papers report (LiveVLM, StreamMem, InfiniPot-V, SelectStream; `latex/literature_table.md`), and its videos are long
(about 3 min to over 2 h). LVBench (Wang et al. 2024) and LongVideoBench (Wu et al. 2024) are different benchmarks.

## 2. Prior check
No MLVU or LongVideoBench row in `ledger.csv`. closed.md (ovo-11) names MLVU as a reopening condition for text records, not relevant here.
`check_loop.py` output: to paste here before submitting.

## 3. Hypothesis
On MLVU videos ≥ 20 min, Later-Use Memory beats Random and DeltaS (our implementation) at M = 8,192, paired per video, reported per
question type. Falsified if it only matches Random, as on Video-MME; that result is reported as is. Control: Random at the same layout.

## 4. Fixed before seeing any result
- Subset: multiple-choice questions of the MLVU dev set on videos of **20 minutes or more** (shorter videos fit almost whole in 8,192
  entries and cannot separate the methods). All such questions, no further selection.
- Streams per video, one job: Later-Use Memory (base), Random (Brand), DeltaS (DSorig) — the `m161.py` variants on 2B.
- Question at video end (offline MLVU protocol); 4 option orders if all questions have 4 options, else the original order only.

## 5. Steps
1. **Data check (no GPU):** download MLVU dev to Spartan (`data/mlvu/`), count videos and multiple-choice questions ≥ 20 min, total video
   hours, option counts, task types. Re-estimate GPU-h from Video-MME (ovo-153/160: about 19.5 GPU-h per stream for 900 videos).
   Bring the count and cost back to Bryan before writing the run script.
2. Question file in the `QALL` format; WeMM / vision features as for Video-MME (ovo-153 `m153w.py`).
3. Script `m165.py` (from `m161.py`, MLVU question loader, other-video read off), smoke, independent review, full run.

## 6. Resources
Estimate (to be confirmed in step 1): about 10 GPU-h per stream × 3 ≈ **30 GPU-h**. Approved by Bryan 2026-12-04 subject to step 1.

## 7. Deliverables
Report, ledger row; table rows = streams, accuracy overall and per task type, base minus row [95% video-level bootstrap]; appendix table
in the paper next to Video-MME and OVO-Bench.

## 8. Step 1 result 2026-12-07 (Yue, with Claude; annotations only, no videos downloaded)
Source: the MLVU dev multiple-choice annotations, `sy1998/MLVU_dev` `mlvu/test-00000-of-00001.parquet` (the `MLVU/MVLU` json files
are gated). All questions have 4 options.

| Subset | Questions | Videos | Video hours |
|---|---|---|---|
| all | 2,174 | 1,122 | 235.5 |
| ≥ 10 min | 492 | 296 | 139.8 |
| **≥ 20 min** | **138** | **81** | **96.7** |
| ≥ 30 min | 48 | 44 | 82.2 |

≥ 20 min by task: ego 51 (on only 4 videos), needle 32, order 25, count 17, anomaly_reco 13; plotQA and topic_reasoning have none.
**Below the stop line in §0 (~500 questions or ~50 videos): 138 questions.** Even ≥ 10 min gives 492, mostly short videos that
fit almost whole in 8,192 entries. Proposal: do not run MLVU; use LongVideoBench (15–60 min tier) as the second long benchmark
instead, after the same annotation-only count. LongVideoBench is a gated dataset: the account used on Spartan has to accept its terms.
Videos were not downloaded (MLVU_dev video zips total 285 GB; the project had 93 GB free).
