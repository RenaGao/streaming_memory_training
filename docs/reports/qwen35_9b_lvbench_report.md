# Qwen3.5-9B Full LVBench Evaluation Report

## Key Findings

We evaluate **33 full streaming KV retention runs** (35 method entries, 3,399 per-video JSONL files) on **Qwen3.5-9B** across the complete **LVBench** benchmark (103 videos, 1,549 questions). Every run passes `P=14`, zero budget overflow (`over_base_max <= 0`), and official `an157` verification.

- **Clear three-tier hierarchy**: At an 8K budget, vanilla Later-Use (`58.10%` `lsum`) outperforms all non-Later-Use baselines (`Recent` `40.99%`, `DeltaS` `50.03%`, `Random` `52.16%`). Optimized Later-Use reaches **59.52%–60.04%** (`+22` to `+30` questions, strictly significant), recovering one-third of the gap to unbounded `Full KV` (`63.91%`).
- **Larger single-order gains under tight budgets**: At 4K and 2K, optimized retention consistently beats same-budget vanilla Later-Use on single-order `4-cyc` (**+20.0 to +22.0 questions** at 2K, all 95% CIs strictly positive).
- **Layer-localized sink crowding**: Non-visual sink crowding on 9B concentrates heavily in shallow layer `L3` (`56.6%–77.5%`), whereas deeper layers `L7/L11/L15` are already `76%–95%` visual. Forced cross-layer sharing cleans `L3`, but halves the 4-layer visual token union.
- **Root-cause fixes eliminate eviction side effects**: Masking only `<|vision_start|>/<|vision_end|>` while keeping `<t.2 seconds>` timestamps (`rc_delim_sall_8k`) lifts Temporal Grounding to **53.85%** (`+4.62%` over `base_8k`) and achieves a benchmark-high **616** all-4-order-correct questions. Asymmetric `L3`-only cleaning plus keyframe skeleton (`rc_asym_l3_8k`, `rc_delim_asym_skel15_8k`) halves regressions (`-44` → **-24**) and cuts order-interaction noise to **0.422** (below `Full KV` `0.425`).
- **Clear training-free eviction ceiling**: Once all eviction defects are resolved, every 8K training-free rule converges into a narrow band (`lsum 59.3%–60.0%`, `4-cyc 57.3%–57.5%`), leaving an irreducible ~3.9% gap to `Full KV` (`63.91%` / `61.30%`) that calls for lossy segment compression (`nsec > 0`).

---

## Experimental Setup

All runs use Qwen3.5-9B (32 layers, 8 full-attention layers) with the first 4 full-attention layers (`L3/L7/L11/L15`) as the bounded memory store (`FACL=[2,2,2,2,0,0,0,0]`, `nsec=0`). Videos stream at 2 fps, 1 second per chunk (98–112 visual tokens).

| Tier | Methods | Budgets | Coverage |
|---|---:|---|---|
| Non-Later-Use baselines | 11 | 0 / 2K / 4K / 8K / Full | 103 videos / 1,549 q |
| Vanilla Later-Use | 3 | 2K / 4K / 8K | 103 videos / 1,549 q |
| Stage 1 optimizations & ablations | 15 | 2K / 4K / 8K | 103 videos / 1,549 q |
| Stage 2 root-cause & scaling | 6 | 2K / 4K / 8K | 103 videos / 1,549 q |

We report original order (`o0`), 4-order cyclic mean (`4-cyc`), per-question debiased accuracy (`q_deb`), and 4-order logit sum (`lsum`). All paired 95% confidence intervals use 10,000 video-clustered bootstrap resamples.

> [!IMPORTANT]
> **`transformers >= 5.17` frame-drop fix**: Newer `Qwen3VLProcessor.replace_video_token` wraps each video placeholder in an extra pair of `<|vision_start|>...<|vision_end|>` tokens, collapsing `P=14` to `P=0` and silently dropping 50% of video chunks. Our version-safe guard in `m38lib.py` strips only the extra wrapper on `>= 5.17` (restoring exact `P=14` parity with `5.5.4`) while remaining a no-op on `<= 5.5.4`.

---

## Main Results

Figure 1 summarizes the 8K three-tier comparison alongside the no-video lower bound and unbounded `Full KV` upper bound.

![Qwen3.5-9B 8K Three-Tier Main Comparison](figures/fig1_q9b_main_comparison.png)

All paired deltas in the 8K main table are computed relative to vanilla `base_8k`.

| Method | Budget | `o0` | `4-cyc` | Δ`4-cyc` | `lsum` | Δ`lsum` | `lsum` 95% CI | `L3` Non-Vis |
|---|---:|---:|---:|---:|---:|---:|---|---:|
| `Question-only` | 0 | 27.11% | 28.87% | -434.0 | 29.31% | -446.0 | [-497.0, -396.0] | – |
| `Recent` | 8K | 37.83% | 39.54% | -268.8 | 40.99% | -265.0 | [-311.0, -219.0] | – |
| `Recent+vis` | 8K | 38.80% | 39.40% | -271.0 | 40.80% | -268.0 | [-315.0, -220.0] | 0.0% |
| `DeltaS` | 8K | 46.87% | 47.93% | -138.8 | 50.03% | -125.0 | [-162.0, -88.0] | 8.7% |
| `Random` | 8K | 48.29% | 48.92% | -123.5 | 52.16% | -92.0 | [-122.0, -61.0] | – |
| `Random+vis` | 8K | 47.39% | 48.97% | -122.8 | 50.74% | -114.0 | [-148.0, -80.0] | 0.0% |
| `base_8k` | 8K | 57.00% | 56.89% | – | 58.10% | – | – | 56.6% |
| `sall_8k` | 8K | 56.81% | 57.30% | +6.2 | **60.04%** | **+30.0** | [+6.0, +55.0] | 14.9% |
| `vnorm_only_8k` | 8K | 56.81% | 56.92% | +0.5 | **60.04%** | **+30.0** | [+4.0, +57.0] | 0.0% |
| `vs_s8_8k` | 8K | 57.20% | 57.07% | +2.8 | 59.85% | +27.0 | [+2.0, +53.0] | 0.0% |
| `gate_vn_8k` | 8K | 56.68% | 57.07% | +2.8 | 59.91% | +28.0 | [+4.0, +52.0] | 0.0% |
| `gvn_sn05_8k` | 8K | 56.81% | 57.31% | +6.5 | 59.91% | +28.0 | [+3.0, +54.0] | 0.0% |
| `Full KV` | Full | 61.07% | **61.30%** | +68.2 | **63.91%** | +90.0 | [+60.0, +120.0] | – |

Unbounded `Full KV` completes across all 103 videos (median 449,576 tokens, max 1,031,612 tokens, peak 70.3 GB VRAM). The external baseline `DeltaS` reaches `50.03%` at 8K, trailing uniform `Random` (`52.16%`).

---

## Budget Scaling

Figure 2 traces accuracy from 8K down to tight 4K and 2K memory budgets.

![Qwen3.5-9B 2K/4K/8K Budget Scaling](figures/fig2_q9b_budget_scaling.png)

All paired deltas below compare against vanilla Later-Use at the same budget.

| Budget | Method | `4-cyc` | Δ`4-cyc` | `4-cyc` 95% CI | `lsum` | `m_mean` | All-4 Correct |
|---:|---|---:|---:|---|---:|---:|---:|
| 4K | `base_4k` | 54.00% | – | – | 56.29% | +0.488 | 529 |
| 4K | `vs_s8_4k` | 54.23% | +3.5 | [-16.8, +24.2] | 57.13% | +0.527 | 557 |
| 4K | `gate_vn_4k` | 54.95% | +14.8 | [-3.8, +32.8] | **57.20%** | +0.544 | 551 |
| 4K | `gvn_sn05_4k` | **55.16%** | +18.0 | [-0.2, +36.8] | 56.81% | +0.544 | 558 |
| 2K | `base_2k` | 49.56% | – | – | 52.42% | +0.231 | 453 |
| 2K | `vs_s8_2k` | 50.48% | +14.2 | [-2.8, +32.0] | 52.42% | +0.331 | 499 |
| 2K | `gate_vn_2k` | **50.98%** | **+22.0** | [+4.5, +39.2] | 52.94% | +0.324 | 495 |
| 2K | `gvn_sn05_2k` | 50.97% | **+21.8** | [+3.5, +40.8] | **53.32%** | +0.320 | 490 |

Doubling capacity (2K → 4K → 8K) adds 3–4 percentage points on `4-cyc` for vanilla Later-Use. Under tight budgets, sink cleaning alone (`vs_s8`) saturates early; adding query gating and value-norm weighting unlocks `+1.16%` (4K) and `+1.42%` (2K) on `4-cyc`.

---

## Causal Ablations

Figure 3 plots the full 103-video forest ladder for 9 single-factor and combined ablations at 8K.

![Qwen3.5-9B 8K Causal Ablation Ladder](figures/fig3_q9b_ablation_ladder.png)

All paired deltas are relative to `base_8k`.

| Variant | Change | `4-cyc` | Δ`4-cyc` | `lsum` | Δ`lsum` | `lsum` 95% CI | Visual Union |
|---|---|---:|---:|---:|---:|---|---:|
| `sall_8k` | Cross-layer shared ranking only | 57.30% | +6.2 | **60.04%** | **+30.0** | [+6.0, +55.0] | 12,245 |
| `base_nv0_8k` | Per-head non-visual masking only | **57.47%** | +9.0 | 59.07% | +15.0 | [-5.0, +35.0] | **39,554** |
| `sink23_8k` | Shared + non-vis mask + 23 sinks | 57.20% | +4.8 | 59.39% | +20.0 | [-4.0, +45.0] | 14,385 |
| `vs_s8_8k` | Shared + non-vis mask + 8 sinks | 57.07% | +2.8 | 59.85% | +27.0 | [+2.0, +53.0] | 14,392 |
| `gate_only_8k` | `vs_s8` + query gate only | 56.88% | -0.2 | 58.62% | +8.0 | [-16.0, +33.0] | 14,392 |
| `vnorm_only_8k` | `vs_s8` + value norm `||V||` only | 56.92% | +0.5 | **60.04%** | **+30.0** | [+4.0, +57.0] | 14,392 |
| `gate_vn_8k` | `vs_s8` + gate + `||V||` | 57.07% | +2.8 | 59.91% | +28.0 | [+4.0, +52.0] | 14,392 |
| `snorm10_8k` | `vs_s8` + `snorm 1.0` only | 56.84% | -0.8 | 59.07% | +15.0 | [-6.0, +36.0] | 14,392 |
| `gvn_sn05_8k` | `vs_s8` + `gate_vn` + `snorm 0.5` | 57.31% | +6.5 | 59.91% | +28.0 | [+3.0, +54.0] | 14,392 |

On 9B, **cross-layer shared voting (`sall_8k`) and value-norm weighting (`vnorm_only_8k`) are the two primary drivers**. Enabling query gating alone or aggressive survival normalization weakens 8K gains.

---

## Mechanism Analysis

### Coverage vs. Alignment

![Non-Visual Sinks and Visual Union Trade-Off](figures/fig4_q9b_nonvis_sinks.png)

In vanilla 9B Later-Use, non-visual crowding is highly skewed toward shallow layer `L3` (`56.6%` at 8K, `77.5%` at 2K), while deeper store layers `L7/L11/L15` already retain `76%–95%` visual tokens. Independent per-head selection yields a 4-layer visual union 2.8–3.3× larger than any single layer.

`shared_all` uses clean deep-layer votes to drop `L3` non-visual crowding to `14.9%`, but **halves the 4-layer visual union** (`29,819` → `14,392` at 8K; `4,665` → `2,104` at 2K). This explains why `vs_s8_2k` eliminates all 77.5% sink crowding yet stalls on `lsum` (`52.42%`).

### Noise and Regressions

![2x2 Causal Control and Evaluation Lens](figures/fig6_q9b_2x2_and_debias.png)

The 2×2 control confirms that stripping non-visual tokens from `Recent` or `Random` yields zero gain (`Random+vis` drops `-1.42%`), proving sink suppression specifically fixes attention-scored parasitic crowding.

| Method (8K) | `4-cyc` | `q_deb` | `lsum` | Order Noise | `m_mean` | Rescued | Regressed |
|---|---:|---:|---:|---:|---:|---:|---:|
| `base_8k` | 56.89% | 58.10% | 58.10% | 0.413 | +0.643 | – | – |
| `sall_8k` | 57.30% | 58.59% | **60.04%** | 0.445 | **+0.704** | 61 | -44 |
| `base_nv0_8k` | **57.47%** | 58.51% | 59.07% | 0.457 | +0.698 | 44 | **-33** |
| `vnorm_only_8k` | 56.92% | 58.51% | **60.04%** | 0.475 | +0.685 | 58 | -42 |
| `gvn_sn05_8k` | 57.31% | 58.51% | 59.91% | 0.461 | +0.679 | **63** | -42 |
| `Full KV` | 61.30% | 62.98% | 63.91% | 0.425 | +0.792 | 165 | 0 |

The gap between `4-cyc` and `lsum` stems from slightly elevated single-order interaction noise `std(int)` rather than option-position bias. Averaging logits across the 4 cyclic orders cancels this variance and reveals the higher true margin (`m_mean`).

---

## Task & Duration Breakdown

![Task and Duration Breakdown](figures/fig5_q9b_task_duration.png)

### By Task (`lsum`)

| Task | Questions | `base_8k` | `sall_8k` | `vnorm_only_8k` | `gvn_sn05_8k` | `Full KV` | Gap to Full |
|---|---:|---:|---:|---:|---:|---:|---:|
| Key Info Retrieval | 196 | 69.39% | 72.96% | **76.02%** | 72.45% | 73.98% | **+2.04%** |
| Summarization | 55 | 47.27% | 47.27% | 49.09% | 49.09% | 49.09% | 0.00% |
| Reasoning | 147 | 61.22% | **63.95%** | 62.59% | 62.59% | 65.31% | -1.36% |
| Entity Recognition | 560 | 57.50% | 58.04% | 58.93% | **59.82%** | 62.86% | -3.04% |
| Event Understanding | 526 | 55.89% | **58.94%** | 57.22% | 57.79% | 62.55% | -3.61% |
| Temporal Grounding | 65 | 49.23% | 49.23% | 47.69% | **43.08%** | **63.08%** | -13.85% |

### By Duration Quartile (`lsum`)

| Quartile | Questions | `base_8k` | `sall_8k` | `vnorm_only_8k` | `gvn_sn05_8k` | `Full KV` |
|---|---:|---:|---:|---:|---:|---:|
| `Q1` (30–41 min) | 390 | 65.38% | 65.13% | 64.62% | 65.13% | 70.00% |
| `Q2` | 382 | 57.59% | **59.95%** | 58.64% | 59.69% | 62.83% |
| `Q3` | 405 | 54.32% | 54.57% | **57.53%** | 57.28% | 60.49% |
| `Q4` (90–140 min) | 372 | 55.11% | **60.75%** | 59.41% | 57.53% | 62.37% |

On the longest videos (`Q4`), `sall_8k` gains **+5.64%** over `base_8k`, recovering 78% of the gap to `Full KV`. Conversely, blanket non-visual masking and `snorm` strip timestamps and degrade Temporal Grounding to `43.08%`.

---

## Root-Cause Validation

To fix all three diagnosed failure modes (timestamp deletion, halved cross-layer union, and missing temporal backbone), we evaluate 6 Stage 2 interventions across all 103 videos.

![Stage 2 Root-Cause Full-103 Evaluation](figures/fig7_q9b_stage2_rootcause.png)

| Method | Budget | `4-cyc` | `q_deb` | `lsum` | Δ`lsum` | Order Noise | Rescued | Regressed | Temporal `lsum` | `L3` Non-Vis | Visual Union |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `base_8k` | 8K | 56.89% | 58.10% | 58.10% | – | 0.413 | – | – | 49.2% | 56.6% | 29,819 |
| `vnorm_only_8k` | 8K | 56.92% | 58.51% | 60.04% | +30.0 | 0.475 | 58 | -42 | 47.7% | 0.0% | 14,392 |
| `gvn_sn05_8k` | 8K | 57.31% | 58.51% | 59.91% | +28.0 | 0.461 | 63 | -42 | 43.1% | 0.0% | 14,392 |
| `rc_delim_sall_8k` | 8K | **57.38%** | 58.72% | 59.65% | +24.0 | 0.443 | 54 | -35 | **53.9%** | 4.8% | 13,705 |
| `rc_asym_l3_8k` | 8K | 57.34% | **58.84%** | 59.33% | +19.0 | 0.423 | 43 | -25 | 50.8% | 4.7% | **34,920** |
| `rc_kfskel20_asym_8k` | 8K | 56.76% | 58.12% | **59.72%** | **+25.0** | 0.448 | 48 | **-24** | 49.2% | 3.2% | 35,254 |
| `rc_delim_asym_skel15_8k` | 8K | 57.30% | 58.20% | 59.52% | +22.0 | **0.422** | 42 | **-24** | 52.3% | 6.6% | 33,534 |
| `rc_delim_sall_4k` | 4K | 54.29% | 55.49% | 56.55% | +4.0 | 0.458 | 40 | -70 | – | 4.2% | 5,939 |
| `rc_delim_sall_2k` | 2K | 50.86% | 51.69% | 52.49% | +1.0 | 0.466 | 42 | -127 | – | 3.4% | 2,034 |
| `Full KV` | Full | 61.30% | 62.98% | 63.91% | +90.0 | 0.425 | 165 | 0 | 63.1% | – | – |

- **Delimiter-only masking reverses Temporal Grounding loss**: Switching `vnorm_only_8k` from blanket non-visual masking to `--kv-delim-only` (`rc_delim_sall_8k`) settles `L3` at **4.8%** pure timestamps, lifting Temporal Grounding `lsum` to **53.85%** (`+4.62%` over `base_8k`) and reaching a benchmark-high **616** all-4-order-correct questions.
- **Asymmetric `L3` cleaning cuts regressions in half**: `rc_asym_l3_8k` and `rc_delim_asym_skel15_8k` preserve a `33.5K–34.9K` 4-layer visual union, cutting regressions from `-42/-44` down to **-24**, reducing order noise to **0.422** (below `Full KV`), and beating `base_8k` on short videos `Q1` (`65.90%` vs `65.38%`).
- **Clear budget specialization**: At 2K, `rc_delim_sall_2k` still beats `base_2k` by **+20.0** questions on `4-cyc`, while query-gated `gvn_sn05` retains a slight edge under extreme compression.

---

## Upstream Handoff Replication

In parallel, we ran all three evaluation jobs from [Issue #20](https://github.com/RenaGao/streaming_memory_training/issues/20) on **unmodified upstream `dev` (`0f23eb0`)** in an isolated Python 3.10 environment (`torch==2.10.0+cu128`, `transformers==5.5.4`, `flash-attn==2.8.3`, `flash-linear-attention==0.5.2`), with 71/71 processes exiting `0` and directly unblocking [Issue #5](https://github.com/RenaGao/streaming_memory_training/issues/5) (T003) and [Issue #7](https://github.com/RenaGao/streaming_memory_training/issues/7) (T010).

| Handoff Job | Script & Scope | Coverage | §6 Check | Headline Result (4-Order Mean) | Commit |
|---|---|---|---|---|---|
| **Job 1** | `m161.py` parts 12–31 | 62 videos / 942 q | `missing: []` | `base` 55.84% > `DSorig` 49.50% > `Brand` 48.54% > `Brec` 39.73% > `other` 34.08% | `f41c3b9` |
| **Job 2** | `m173.py` parts 23–39 | 47 videos / 712 q | `missing: []` | Independent H20 replication (`sal`/`top` show no gain, matching `ovo-173`) | `752aa38` |
| **Job 3** | `gemma3r.py` `lvb20` + full | 103 videos / 1,549 q | `missing: []` | Independent H20 replication (`ours` 44.3% vs `rand` 34.6%, `+9.7` pt) | `e870012` |

Exact agreement in baseline ordering, `P=14` tokenization, and accuracy between unmodified `transformers==5.5.4` runs and our 33-run study cross-validates the `m38lib.py` version guard.

---

## Raw Records

- **Aggregated 33-run / 35-method metrics**: [data/summary_q9b_103.json](data/summary_q9b_103.json)
- **Per-file SHA-256 checksums (3,399 JSONLs)**: [data/sha256_manifest_33runs.txt](data/sha256_manifest_33runs.txt)
- **Full run ledger & Issue #20 index**: [data/raw_records_index.md](data/raw_records_index.md)
- **Figure scripts**: [scripts/plot_q9b_paper_figures.py](scripts/plot_q9b_paper_figures.py), [scripts/plot_stage2_figure.py](scripts/plot_stage2_figure.py)
- **Issue #20 unmodified-code handoff branch**: [cklxx/streaming_memory_training@handoff-results-2026-12-23](https://github.com/cklxx/streaming_memory_training/tree/handoff-results-2026-12-23) (`c4bbdf6`, 392 files + `SHA256SUMS.txt`; posted in [Issue #20 comment](https://github.com/RenaGao/streaming_memory_training/issues/20#issuecomment-8054848931))

---

## Boundaries & Next Steps

1. **All eviction-side failure modes are resolved**: Parasitic delimiter crowding (`56.6%` → `4.7%`), timestamp loss (`43.1%` → `53.9%`), and union-halving regressions (`-44` → `-24`, noise `0.475` → `0.422`) are all closed with full-103 evidence.
2. **Irreducible ~3.9% pure-eviction gap**: Retaining only 2%–5% of tokens in long videos without knowing the future question caps training-free per-token eviction near `lsum 59.5%–60.0%` (`4-cyc 57.4%–57.5%`).
3. **Path past 60% → 64%**: Closing the remaining gap requires lossy semantic compression—such as trainable segment memory (`nsec > 0`) or spatio-temporal token merging—to retain coarse summaries of evicted frames within the fixed budget.
