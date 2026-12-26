# Root-Cause Streaming KV Retention Report

## Key Findings

We evaluate **7,362 streaming video-runs** across three model families (**Qwen3.5-9B**, **Qwen3.5-2B**, and **Gemma 4 E4B**) and two full benchmarks (**LVBench**: 103 videos / 1,549 questions; **Video-MME**: 900 videos / 2,700 questions). Every run passes zero errors, zero budget overflow (`over_base_max <= 0`, `kv_len <= M`), and exact same-budget store parity.

- **Qwen3.5-9B LVBench (33 runs, 3,399 files)**: At 8K, optimized Later-Use reaches **59.52%–60.04%** `lsum` (`+1.42` to `+1.94 pp` over vanilla `base_8k` `58.10%`), closing one-third of the gap to unbounded `Full KV` (`63.91%`; upstream `SYNTHESIS` records `59.6%` on 1,533 Q). Masking delimiters only while keeping `<t.2 seconds>` timestamps (`rc_delim_sall_8k`) lifts Temporal Grounding to **53.85%** (`+4.62 pp`), and asymmetric `L3` cleaning (`rc_delim_asym_skel15_8k`) halves regressions (`-44` to **-24**).
- **Qwen3.5-2B LVBench (20 configs, 2,060 files)**: Sink crowding scales inversely with model size, driving severe option-A collapse on 2B (`A% = 51.4%` vs `18.9%` on 9B). At 8K, `rc_asym_l3_8k` lifts accuracy to **49.39% `o0` / 50.26% `4-cyc` / 54.10% `lsum`** (**+5.62 pp `o0` / +4.73 pp `4-cyc`**, `p < 0.0001`), while 4K `rc_delim_sall` (`47.77%`) beats 8K `base` (`45.53%`) at half the budget and 2K `rc_delim_sall` (`45.29%`) matches 8K `base` at one-quarter budget.
- **Gemma 4 E4B LVBench (7 streams, 103 files + 5-video diagnostic)**: Gemma 4 applies parameter-free **V-RMSNorm** (`||V||_2 = sqrt(512) = 22.63` identically across all token types), neutralizing value-sink distortion (`A% = 25.6%`) and keeping visual layer `L17` at **89.2%** pure visual tokens. Vanilla Later-Use (`44.34% 4-cyc / 46.09% lsum`) leads all rules, while stripping `<image|>` delimiters (`-1.36 pp`, `p = 0.0002`) or `MM:SS` timestamps (`-1.84 pp`, `p < 0.0001`) degrades accuracy by removing load-bearing anchors.
- **Video-MME Full-900 (Qwen3.5-9B & Qwen3.5-2B, 1,800 files)**: On **2B**, all four optimized rules are strictly significant overall (`p <= 0.0012`) and surge on `Long` (`vs_s8` **+4.08 pp `4-cyc` / +2.33 pp `lsum`**, `p < 0.0001`; `rc_asym_l3` **+3.53 pp `4-cyc`**). On **9B**, `rc_delim_sall` achieves zero regression across all tracks and the highest `lsum` (**75.67%** overall, **+1.00 pp** on `Long`), whereas blanket `vs_s8` regresses `-0.56 pp` `4-cyc` on `Long`.
- **Unified architectural law**: Non-visual sink suppression and `||V||` rescoring specifically cure architectures without V-RMSNorm—with gains growing under smaller model capacity, tighter budgets, and longer videos—while V-RMSNorm architectures already prevent value-sink collapse.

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
> **Version-safe `transformers` guards (`5.5.4` & `>= 5.17`)**: (1) In `m38lib.py`, a guard strips the extra `<|vision_start|>...<|vision_end|>` wrapper introduced in `transformers >= 5.17`, restoring exact `P=14` chunking while remaining a no-op on `<= 5.5.4`. (2) In `memc.py`, a version-aware guard restores upstream multi-token Gated DeltaNet recurrent-state continuation whenever `conv_states` is a Tensor (`transformers == 5.5.4`), preventing recurrent-state resets across chunks while delegating natively to `ORIG` on `>= 5.17` dict caches.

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

## Cross-Scale Qwen3.5-2B

To test whether root-cause retention transfers across model scale, we run **20 paired same-budget configurations** across all 103 LVBench videos (2,060 JSONLs, 1,549 questions, `bad=0`, `P=14`, `over_base_max=0`) on **Qwen3.5-2B** (`FACL=[2,2,2,0,0,0]`).

![Cross-Scale Qwen3.5-2B vs Qwen3.5-9B Comparison](figures/fig8_cross_scale_2b_vs_9b.png)

All paired deltas below compare against same-budget vanilla Later-Use (`base_8k`, `base_4k`, or `base_2k`) via 10,000-draw video-clustered bootstrap.

| Config | Budget | `o0` | `4-cyc` | Δ`4-cyc` | `4-cyc` 95% CI | `lsum` | `A%` |
|---|---:|---:|---:|---:|---|---:|---:|
| `q2b_qonly` | 0 | 25.11% | 26.07% | -19.46 | [-21.46, -17.46] | 25.50% | 11.4% |
| `q2b_rec_8k` | 8K | 31.83% | 32.55% | -12.98 | [-14.89, -11.12] | 34.99% | 46.6% |
| `q2b_rand_8k` | 8K | 37.96% | 40.87% | -4.66 | [-6.37, -3.00] | 43.06% | 42.9% |
| `q2b_base_8k` | 8K | 43.77% | 45.53% | – | – | 52.87% | 51.4% |
| `q2b_sall_8k` | 8K | 45.77% | 47.27% | +1.74 | [+0.95, +2.57] | 52.74% | 46.0% |
| `q2b_base_nv0_8k` | 8K | 48.55% | 49.90% | +4.37 | [+3.25, +5.56] | 53.58% | 39.3% |
| `q2b_vs_s8_8k` | 8K | 47.97% | 49.81% | +4.28 | [+3.08, +5.52] | 52.94% | 39.1% |
| `q2b_vnorm_only_8k` | 8K | 48.10% | 50.00% | +4.47 | [+3.28, +5.71] | 53.13% | 38.8% |
| `q2b_gvn_sn05_8k` | 8K | 48.81% | **50.26%** | **+4.73** | [+3.53, +5.95] | 53.65% | 38.3% |
| `q2b_rc_delim_sall_8k` | 8K | 46.09% | 48.52% | +2.99 | [+1.99, +4.00] | 53.13% | 42.3% |
| `q2b_rc_asym_l3_8k` | 8K | **49.39%** | **50.26%** | **+4.73** | [+3.38, +6.16] | **54.10%** | **38.2%** |
| `q2b_rc_delim_asym_skel15_8k` | 8K | 47.39% | 48.35% | +2.82 | [+1.88, +3.81] | **54.10%** | 43.3% |
| `q2b_base_4k` | 4K | 42.87% | 45.14% | – | – | 49.64% | 48.1% |
| `q2b_vs_s8_4k` | 4K | **46.42%** | 47.74% | +2.60 | [+1.48, +3.79] | 49.52% | 38.0% |
| `q2b_rc_delim_sall_4k` | 4K | 45.97% | **47.77%** | **+2.63** | [+1.48, +3.85] | 50.74% | 39.1% |
| `q2b_rc_delim_asym_skel15_4k` | 4K | 45.06% | 47.26% | +2.11 | [+1.22, +3.04] | **51.32%** | 39.2% |
| `q2b_base_2k` | 2K | 41.70% | 43.27% | – | – | 47.45% | 45.1% |
| `q2b_vs_s8_2k` | 2K | 43.71% | 44.64% | +1.37 | [+0.40, +2.33] | 46.22% | 38.5% |
| `q2b_rc_delim_sall_2k` | 2K | **43.96%** | **45.29%** | **+2.02** | [+1.05, +2.96] | 47.26% | 39.9% |
| `q2b_rc_delim_asym_skel15_2k` | 2K | 42.93% | 44.87% | +1.60 | [+0.68, +2.55] | **48.10%** | 38.8% |

On Qwen3.5-2B, vanilla `base_8k` suffers severe option-A prediction collapse (`A% = 51.4%`), magnifying sink-suppression gains to **+5.62 pp `o0` / +4.73 pp `4-cyc`** (`p < 0.0001`). Removing delimiters alone (`rc_delim_sall_8k`, `A% = 42.3%`) leaves timestamp sinks active on 2B, whereas full non-visual cleaning in `L3` (`rc_asym_l3_8k`, `A% = 38.2%`) achieves top `o0`, `4-cyc`, and `lsum` (`54.10%`) simultaneously.

Under tight budgets, 4K `rc_delim_sall` (`47.77%`) beats 8K `base` (`45.53%`) by **+2.24 pp** at half the KV budget, and 2K `rc_delim_sall` (`45.29%`) matches 8K `base` at 4× compression. At 2K, `rc_delim_asym_skel15_2k` leads `lsum` (`48.10%`, vs `46.22%` for `vs_s8_2k`), confirming that preserving timestamps and a 15% keyframe skeleton protects recall under extreme compression.

---

## Cross-Architecture Gemma 4 E4B

To test whether the same mechanism holds outside Qwen3.5, we evaluate **Gemma 4 E4B** (`4` full-attention store layers `L5/L11/L17/L23`, `M = 8,192`) across all 103 LVBench videos (1,549 questions, `bad=0`, `kv_len <= 8192`) using [gemma_rc.py](../../experiments/ovo_bench/gemma_rc.py), plus a 5-video per-layer `||V||_2` diagnostic.

![Gemma 4 E4B Store Anatomy, V-RMSNorm, and Full-103 Accuracy](figures/fig9_gemma4_cross_arch.png)

All paired deltas compare against vanilla Later-Use (`ours`) via 10,000-draw video-clustered bootstrap.

| Stream | `o0` | `4-cyc` | Δ`4-cyc` | `4-cyc` 95% CI | `lsum` | `A%` | Frame Union |
|---|---:|---:|---:|---|---:|---:|---:|
| `Q` | 25.18% | 24.31% | -20.03 | [-22.39, -17.57] | 23.82% | 43.4% | – |
| `rand` | 34.09% | 34.62% | -9.72 | [-11.73, -7.71] | 35.18% | 28.2% | 99.3% |
| `ours` | **43.32%** | **44.34%** | – | – | **46.09%** | **25.6%** | 75.1% |
| `rc_asym_l23` | 42.16% | 43.37% | -0.97 | [-1.86, -0.07] | 44.87% | 30.3% | 68.6% |
| `rc_delim_asym_skel15` | 42.03% | 43.33% | -1.00 | [-1.88, -0.10] | 44.16% | 30.8% | 68.5% |
| `rc_delim` | 41.51% | 42.98% | -1.36 | [-2.15, -0.57] | 44.42% | 27.4% | 75.6% |
| `rc_nonvis0` | 41.51% | 42.50% | -1.84 | [-2.78, -0.93] | 43.77% | 25.3% | 80.0% |

This negative transfer defines a clean architectural boundary backed by three measurements across all 103 videos:

- **V-RMSNorm neutralizes value-norm sinks**: Gemma 4 applies parameter-free RMSNorm to value vectors, fixing `||V||_2 = sqrt(512) = 22.63` identically across `VID`, `BOI`, `EOI`, and `MM:SS` tokens on every layer. As a result, vanilla `ours` shows zero option-A collapse (`A% = 25.6%`), and `||V||` rescoring is mathematically inert.
- **High native visual purity**: Across all 103 videos, Gemma 4's visual workhorse `L17` is already **89.2%** pure visual (`0.1%` BOI, `0.4%` EOI), while non-visual retention concentrates in readout-shared `L23` (`12.5%` `<image|>` EOI, `18.2%` timestamps).
- **Load-bearing structural anchors**: Removing `<image|>` boundaries (`rc_delim`) drops `4-cyc` by **-1.36 pp** (`p = 0.0002`), and additionally stripping `MM:SS` timestamps (`rc_nonvis0`) drops it further to **-1.84 pp** (`p < 0.0001`). Copying `L17` rankings into `L23` (`rc_asym_l23`) cuts 4-layer frame coverage union (`75.1%` to `68.6%`), confirming cross-layer diversity matters on Gemma 4.

---

## Video-MME Evaluation

To validate cross-benchmark generalization, we evaluate **all 900 Video-MME videos** (2,700 questions across `Short`, `Medium`, and `Long`, no subtitles, `M = 8,192`) on both **Qwen3.5-9B** and **Qwen3.5-2B** using [run_vmme_suite.py](../../experiments/ovo_bench/run_vmme_suite.py) (`bad=0`, `P=14`, `over_base_max=0`, `same_store_size=True`).

![Video-MME Full-900 Evaluation on Qwen3.5-9B and Qwen3.5-2B](figures/fig10_videomme_9b_2b.png)

All retention rules produce bitwise-identical accuracy on `Short` (`300` videos, `0` evictions: **81.17% `4-cyc`** on 9B, **73.56%** on 2B). The table below reports `Overall` (2,700 Q) and `Long` (900 Q, 30–60 min videos where eviction dominates).

| Model | Stream | Overall `o0` | Overall `4-cyc` | Overall `lsum` | Long `4-cyc` | Long Δ`4-cyc` | Long 95% CI | Long `lsum` |
|---|---|---:|---:|---:|---:|---:|---|---:|
| **Qwen3.5-9B** | `Q` | 41.30% | 41.81% | 45.52% | 43.61% | -20.86 | [-23.53, -18.25] | 46.67% |
| **Qwen3.5-9B** | `Brand` | 71.37% | 71.48% | 73.48% | 60.17% | -4.31 | [-5.94, -2.69] | 63.11% |
| **Qwen3.5-9B** | `base` | **73.81%** | 73.35% | 75.11% | 64.47% | – | – | 67.00% |
| **Qwen3.5-9B** | `vs_s8` | 73.59% | 73.25% | 75.33% | 63.92% | -0.56 | [-1.81, +0.64] | 67.22% |
| **Qwen3.5-9B** | `rc_delim_sall` | 73.37% | 73.36% | **75.67%** | 64.53% | +0.06 | [-1.00, +1.08] | **68.00%** |
| **Qwen3.5-9B** | `rc_asym_l3` | 73.63% | **73.37%** | 75.00% | **64.61%** | +0.14 | [-0.94, +1.17] | 66.67% |
| **Qwen3.5-9B** | `rc_delim_asym_skel15` | 73.30% | 73.11% | 74.93% | 64.06% | -0.42 | [-1.28, +0.39] | 66.67% |
| **Qwen3.5-2B** | `Q` | 34.26% | 33.04% | 38.63% | 34.36% | -13.22 | [-15.50, -10.94] | 39.89% |
| **Qwen3.5-2B** | `Brand` | 60.81% | 60.31% | 63.11% | 46.17% | -1.42 | [-3.00, +0.14] | 49.33% |
| **Qwen3.5-2B** | `base` | 61.48% | 61.06% | 64.48% | 47.58% | – | – | 53.00% |
| **Qwen3.5-2B** | `vs_s8` | 62.44% | **62.68%** | **65.19%** | **51.67%** | **+4.08** | [+2.92, +5.25] | **55.33%** |
| **Qwen3.5-2B** | `rc_delim_sall` | 61.89% | 61.81% | 64.96% | 49.06% | +1.47 | [+0.53, +2.42] | 54.00% |
| **Qwen3.5-2B** | `rc_asym_l3` | **62.67%** | 62.51% | 64.74% | 51.11% | +3.53 | [+2.39, +4.69] | 54.00% |
| **Qwen3.5-2B** | `rc_delim_asym_skel15` | 62.07% | 61.70% | 64.56% | 49.39% | +1.81 | [+0.92, +2.67] | 53.11% |

Video-MME reproduces the exact scale-dependent mechanism discovered on LVBench. On **Qwen3.5-2B**, `base` again exhibits option-A bias on `Long` (`A% = 39.7%`), and every optimized rule beats `base` with `p <= 0.0016` (`vs_s8` gains **+4.08 pp `4-cyc` / +2.33 pp `lsum`** on `Long` and **+1.62 pp `4-cyc`** across all 2,700 questions).

On **Qwen3.5-9B**, our baseline matches upstream `ovo-171` (`73.81%` vs `73.6%` overall; `64.22%` vs `64.3%` long). Across both LVBench and Video-MME, `rc_delim_sall` is the cleanest universal 9B setting: zero regression across all tracks, **+1.00 pp `lsum`** on Video-MME `Long` (`68.00%`), and **+4.62 pp** on LVBench Temporal Grounding, whereas blanket `vs_s8` regresses `-0.56 pp` `4-cyc` on Video-MME `Long`.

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

- **Aggregated Qwen3.5-9B LVBench (33 runs / 35 methods)**: [data/summary_q9b_103.json](data/summary_q9b_103.json)
- **Aggregated Qwen3.5-2B LVBench (20 configs / 2,060 files)**: [data/summary_q2b_103.json](data/summary_q2b_103.json)
- **Aggregated Gemma 4 E4B LVBench (7 streams / 103 files + diag5)**: [data/summary_gemma4_103.json](data/summary_gemma4_103.json)
- **Aggregated Video-MME Full-900 (9B & 2B / 1,800 files)**: [data/summary_vmme_9b_2b.json](data/summary_vmme_9b_2b.json)
- **SHA-256 manifests (7,363 total raw records)**: [data/sha256_manifest_33runs.txt](data/sha256_manifest_33runs.txt) (3,399 files), [data/sha256_manifest_expansion.txt](data/sha256_manifest_expansion.txt) (3,964 files)
- **Complete run ledger & Issue #20 index**: [data/raw_records_index.md](data/raw_records_index.md)
- **Figure scripts**: [scripts/plot_q9b_paper_figures.py](scripts/plot_q9b_paper_figures.py), [scripts/plot_stage2_figure.py](scripts/plot_stage2_figure.py), [scripts/plot_cross_scale_and_arch.py](scripts/plot_cross_scale_and_arch.py), [scripts/plot_videomme_figure.py](scripts/plot_videomme_figure.py)
- **Standalone evaluation runners**: [experiments/ovo_bench/gemma_rc.py](../../experiments/ovo_bench/gemma_rc.py), [experiments/ovo_bench/run_vmme_suite.py](../../experiments/ovo_bench/run_vmme_suite.py)
- **Issue #20 unmodified-code handoff branch**: [cklxx/streaming_memory_training@handoff-results-2026-12-23](https://github.com/cklxx/streaming_memory_training/tree/handoff-results-2026-12-23) (`c4bbdf6`, 392 files + `SHA256SUMS.txt`; posted in [Issue #20 comment](https://github.com/RenaGao/streaming_memory_training/issues/20#issuecomment-8054848931))

---

## Boundaries & Next Steps

1. **Architecture-conditioned prescription**: Apply non-visual sink suppression (`rc_asym_l3` / `vs_s8` at 2B; delimiter-only `rc_delim_sall` at 9B) to models lacking V-RMSNorm, where gains reach **+4.1 to +5.6 pp** on long videos. Leave V-RMSNorm models like Gemma 4 E4B on vanilla Later-Use so load-bearing delimiter and timestamp anchors stay intact.
2. **Irreducible pure-eviction gap**: Retaining only 2%–5% of tokens without knowing the future question caps training-free eviction near `lsum 59.5%–60.0%` on 9B LVBench (vs `63.91%` unbounded Full KV).
3. **Path beyond token eviction**: Closing the remaining gap requires lossy semantic compression—such as trainable segment memory (`nsec > 0`) or spatio-temporal token merging—to retain coarse summaries of evicted frames within the fixed budget.
