# Qwen3.5-9B Full LVBench Evaluation Report (Stage 1: 27 Runs)

> **Note**: This Stage 1 report covers the initial 27 full-103 runs (29 method entries, 6 figures). For the complete 33-run evaluation including Stage 2 root-cause fixes (`--kv-delim-only`, `--kv-asym-l3`, `--kv-kf-skel`), Fig 7, and the 3,399-JSONL SHA-256 manifest, see [PR #22](https://github.com/RenaGao/streaming_memory_training/pull/22).

## Key Findings

We evaluate **27 full streaming KV retention runs** (29 method entries) on **Qwen3.5-9B** across complete **LVBench** (103 videos, 1,549 questions), all passing `P=14`, zero budget overflow (`over_base_max <= 0`), and official `an157` checks.

- **Three-tier hierarchy**: At an 8K budget, vanilla Later-Use (`58.10%` `lsum`) decisively outperforms non-Later-Use baselines (`Recent` `40.99%`, `DeltaS` `50.03%`, `Random` `52.16%`). Optimized Later-Use reaches **59.85%–60.04%** (`+27` to `+30` questions, strictly significant), recovering one-third of the gap to unbounded `Full KV` (`63.91%`).
- **Larger tight-budget gains**: At 4K and 2K, `gate_vn` and `gvn_sn05` achieve consistent single-order `4-cyc` gains over same-budget vanilla Later-Use (**+22.0 / +21.8 questions** at 2K, 95% CIs strictly positive).
- **Layer-localized crowding & union trade-off**: Non-visual sinks concentrate in shallow layer `L3` (`56.6%–77.5%`), whereas `L7/L11/L15` are already `76%–95%` visual. Cross-layer sharing cleans `L3`, but halves the 4-layer visual union.
- **Root-cause diagnosis for Stage 2**: Blanket non-visual masking deletes `<t.2 seconds>` timestamps (hurting Temporal Grounding to `43.08%`), and forced sharing increases regressions (`-42/-44`). Both are addressed in [PR #22](https://github.com/RenaGao/streaming_memory_training/pull/22).

---

## Experimental Setup

All runs use Qwen3.5-9B (32 layers, 8 full-attention layers, store layers `L3/L7/L11/L15`, `nsec=0`) with 2 fps streaming (1 second per chunk, 98–112 visual tokens).

| Tier | Methods | Budgets | Coverage |
|---|---:|---|---|
| Non-Later-Use baselines | 11 | 0 / 2K / 4K / 8K / Full | 103 videos / 1,549 q |
| Vanilla Later-Use | 3 | 2K / 4K / 8K | 103 videos / 1,549 q |
| Stage 1 optimizations & ablations | 15 | 2K / 4K / 8K | 103 videos / 1,549 q |

> [!IMPORTANT]
> **`transformers >= 5.17` frame-drop fix**: `m38lib.py` adaptively strips the extra `<|vision_start|>...<|vision_end|>` wrapper introduced in newer `Qwen3VLProcessor`, restoring exact `P=14` parity with `transformers 5.5.4` while remaining a no-op on `<= 5.5.4`.

---

## Main Results (8K)

![Qwen3.5-9B 8K Three-Tier Main Comparison](figures/fig1_q9b_main_comparison.png)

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

---

## Budget Scaling (2K / 4K / 8K)

![Qwen3.5-9B 2K/4K/8K Budget Scaling](figures/fig2_q9b_budget_scaling.png)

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

---

## Causal Ablations & Mechanism

![Qwen3.5-9B 8K Causal Ablation Ladder](figures/fig3_q9b_ablation_ladder.png)

![Non-Visual Sinks and Visual Union Trade-Off](figures/fig4_q9b_nonvis_sinks.png)

![2x2 Causal Control and Evaluation Lens](figures/fig6_q9b_2x2_and_debias.png)

![Task and Duration Breakdown](figures/fig5_q9b_task_duration.png)

Complete aggregated JSON data is in [data/summary_q9b_103.json](data/summary_q9b_103.json), and plotting code is in [scripts/plot_q9b_paper_figures.py](scripts/plot_q9b_paper_figures.py).
