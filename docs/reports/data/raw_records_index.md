# Raw Records & Audit Index

## Full 33-Run Qwen3.5-9B Evaluation Ledger

All 33 independent runs (35 method entries) completed on full LVBench (103 videos, 1,549 questions, `P=14`, `over_base_max <= 0`). Per-file SHA-256 checksums for all 3,399 raw JSONL files are stored in [sha256_manifest_33runs.txt](sha256_manifest_33runs.txt); aggregated metrics and bootstrap CIs are in [summary_q9b_103.json](summary_q9b_103.json).

| Method ID | Run Tag | Tier | Budget | Videos | Questions | `o0` | `4-cyc` | `lsum` | SHA-256 Files |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `q9b_qonly` | `q9b_qonly` | `no_lu` | 0 | 103 | 1549 | 27.11% | 28.87% | 29.31% | 103 |
| `q9b_fullkv` | `q9b_fullkv` | `no_lu` | -1 | 103 | 1549 | 61.07% | 61.30% | 63.91% | 103 |
| `q9b_deltas_8k` | `q9b_deltas_8k` | `no_lu` | 8192 | 103 | 1549 | 46.87% | 47.93% | 50.03% | 103 |
| `q9b_rec_8k` | `q9b_base_8k` | `no_lu` | 8192 | 103 | 1549 | 37.83% | 39.54% | 40.99% | 103 |
| `q9b_rand_8k` | `q9b_base_8k` | `no_lu` | 8192 | 103 | 1549 | 48.29% | 48.92% | 52.16% | 103 |
| `q9b_rec_vis_8k` | `q9b_rec_vis_8k` | `no_lu` | 8192 | 103 | 1549 | 38.80% | 39.40% | 40.80% | 103 |
| `q9b_rand_vis_8k` | `q9b_rand_vis_8k` | `no_lu` | 8192 | 103 | 1549 | 47.39% | 48.97% | 50.74% | 103 |
| `q9b_rec_4k` | `q9b_rec_4k` | `no_lu` | 4096 | 103 | 1549 | 37.38% | 38.40% | 39.90% | 103 |
| `q9b_rand_4k` | `q9b_rand_4k` | `no_lu` | 4096 | 103 | 1549 | 44.67% | 44.80% | 48.03% | 103 |
| `q9b_rec_2k` | `q9b_rec_2k` | `no_lu` | 2048 | 103 | 1549 | 36.28% | 36.80% | 38.73% | 103 |
| `q9b_rand_2k` | `q9b_rand_2k` | `no_lu` | 2048 | 103 | 1549 | 41.06% | 41.09% | 43.38% | 103 |
| `q9b_base_8k` | `q9b_base_8k` | `lu_base` | 8192 | 103 | 1549 | 57.00% | 56.89% | 58.10% | 103 |
| `q9b_base_4k` | `q9b_base_4k` | `lu_base` | 4096 | 103 | 1549 | 53.91% | 54.00% | 56.29% | 103 |
| `q9b_base_2k` | `q9b_base_2k` | `lu_base` | 2048 | 103 | 1549 | 49.64% | 49.56% | 52.42% | 103 |
| `q9b_vs_s8_8k` | `q9b_vs_s8_8k` | `ours` | 8192 | 103 | 1549 | 57.20% | 57.07% | 59.85% | 103 |
| `q9b_gate_vn_8k` | `q9b_gate_vn_8k` | `ours` | 8192 | 103 | 1549 | 56.68% | 57.07% | 59.91% | 103 |
| `q9b_gvn_sn05_8k` | `q9b_gvn_sn05_8k` | `ours` | 8192 | 103 | 1549 | 56.81% | 57.31% | 59.91% | 103 |
| `q9b_vs_s8_4k` | `q9b_vs_s8_4k` | `ours` | 4096 | 103 | 1549 | 53.45% | 54.23% | 57.13% | 103 |
| `q9b_gate_vn_4k` | `q9b_gate_vn_4k` | `ours` | 4096 | 103 | 1549 | 55.97% | 54.95% | 57.20% | 103 |
| `q9b_gvn_sn05_4k` | `q9b_gvn_sn05_4k` | `ours` | 4096 | 103 | 1549 | 55.20% | 55.16% | 56.81% | 103 |
| `q9b_vs_s8_2k` | `q9b_vs_s8_2k` | `ours` | 2048 | 103 | 1549 | 49.77% | 50.48% | 52.42% | 103 |
| `q9b_gate_vn_2k` | `q9b_gate_vn_2k` | `ours` | 2048 | 103 | 1549 | 49.52% | 50.98% | 52.94% | 103 |
| `q9b_gvn_sn05_2k` | `q9b_gvn_sn05_2k` | `ours` | 2048 | 103 | 1549 | 50.03% | 50.97% | 53.32% | 103 |
| `q9b_sall_8k` | `q9b_sall_8k` | `ablate` | 8192 | 103 | 1549 | 56.81% | 57.30% | 60.04% | 103 |
| `q9b_base_nv0_8k` | `q9b_base_nv0_8k` | `ablate` | 8192 | 103 | 1549 | 56.42% | 57.47% | 59.07% | 103 |
| `q9b_sink23_8k` | `q9b_sink23_8k` | `ablate` | 8192 | 103 | 1549 | 57.07% | 57.20% | 59.39% | 103 |
| `q9b_gate_only_8k` | `q9b_gate_only_8k` | `ablate` | 8192 | 103 | 1549 | 56.68% | 56.88% | 58.62% | 103 |
| `q9b_vnorm_only_8k` | `q9b_vnorm_only_8k` | `ablate` | 8192 | 103 | 1549 | 56.81% | 56.92% | 60.04% | 103 |
| `q9b_snorm10_8k` | `q9b_snorm10_8k` | `ablate` | 8192 | 103 | 1549 | 56.55% | 56.84% | 59.07% | 103 |
| `rc_delim_sall_8k` | `rc_delim_sall_8k` | `stage2` | 8192 | 103 | 1549 | 56.88% | 57.38% | 59.65% | 103 |
| `rc_asym_l3_8k` | `rc_asym_l3_8k` | `stage2` | 8192 | 103 | 1549 | 56.68% | 57.34% | 59.33% | 103 |
| `rc_kfskel20_asym_8k` | `rc_kfskel20_asym_8k` | `stage2` | 8192 | 103 | 1549 | 56.23% | 56.76% | 59.72% | 103 |
| `rc_delim_asym_skel15_8k` | `rc_delim_asym_skel15_8k` | `stage2` | 8192 | 103 | 1549 | 56.62% | 57.30% | 59.52% | 103 |
| `rc_delim_sall_4k` | `rc_delim_sall_4k` | `stage2` | 4096 | 103 | 1549 | 53.13% | 54.29% | 56.55% | 103 |
| `rc_delim_sall_2k` | `rc_delim_sall_2k` | `stage2` | 2048 | 103 | 1549 | 49.97% | 50.86% | 52.49% | 103 |

## Cross-Scale Qwen3.5-2B Full LVBench Ledger

All 20 paired same-budget runs completed on full LVBench (103 videos, 1,549 questions, `bad=0`, `P=14`, `over_base_max=0`, `store_mismatch=0`). Per-file SHA-256 checksums for all 2,060 JSONLs are in [sha256_manifest_expansion.txt](sha256_manifest_expansion.txt); aggregated bootstrap metrics are in [summary_q2b_103.json](summary_q2b_103.json).

| Run Tag | Budget | Videos | Questions | `o0` | `4-cyc` | `lsum` | `A%` | SHA-256 Files |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `q2b_qonly` | 0 | 103 | 1549 | 25.11% | 26.07% | 25.50% | 11.4% | 103 |
| `q2b_rec_8k` | 8192 | 103 | 1549 | 31.83% | 32.55% | 34.99% | 46.6% | 103 |
| `q2b_rand_8k` | 8192 | 103 | 1549 | 37.96% | 40.87% | 43.06% | 42.9% | 103 |
| `q2b_base_8k` | 8192 | 103 | 1549 | 43.77% | 45.53% | 52.87% | 51.4% | 103 |
| `q2b_sall_8k` | 8192 | 103 | 1549 | 45.77% | 47.27% | 52.74% | 46.0% | 103 |
| `q2b_base_nv0_8k` | 8192 | 103 | 1549 | 48.55% | 49.90% | 53.58% | 39.3% | 103 |
| `q2b_vs_s8_8k` | 8192 | 103 | 1549 | 47.97% | 49.81% | 52.94% | 39.1% | 103 |
| `q2b_vnorm_only_8k` | 8192 | 103 | 1549 | 48.10% | 50.00% | 53.13% | 38.8% | 103 |
| `q2b_gvn_sn05_8k` | 8192 | 103 | 1549 | 48.81% | 50.26% | 53.65% | 38.3% | 103 |
| `q2b_rc_delim_sall_8k` | 8192 | 103 | 1549 | 46.09% | 48.52% | 53.13% | 42.3% | 103 |
| `q2b_rc_asym_l3_8k` | 8192 | 103 | 1549 | 49.39% | 50.26% | 54.10% | 38.2% | 103 |
| `q2b_rc_delim_asym_skel15_8k` | 8192 | 103 | 1549 | 47.39% | 48.35% | 54.10% | 43.3% | 103 |
| `q2b_base_4k` | 4096 | 103 | 1549 | 42.87% | 45.14% | 49.64% | 48.1% | 103 |
| `q2b_vs_s8_4k` | 4096 | 103 | 1549 | 46.42% | 47.74% | 49.52% | 38.0% | 103 |
| `q2b_rc_delim_sall_4k` | 4096 | 103 | 1549 | 45.97% | 47.77% | 50.74% | 39.1% | 103 |
| `q2b_rc_delim_asym_skel15_4k` | 4096 | 103 | 1549 | 45.06% | 47.26% | 51.32% | 39.2% | 103 |
| `q2b_base_2k` | 2048 | 103 | 1549 | 41.70% | 43.27% | 47.45% | 45.1% | 103 |
| `q2b_vs_s8_2k` | 2048 | 103 | 1549 | 43.71% | 44.64% | 46.22% | 38.5% | 103 |
| `q2b_rc_delim_sall_2k` | 2048 | 103 | 1549 | 43.96% | 45.29% | 47.26% | 39.9% | 103 |
| `q2b_rc_delim_asym_skel15_2k` | 2048 | 103 | 1549 | 42.93% | 44.87% | 48.10% | 38.8% | 103 |

## Cross-Architecture Gemma 4 E4B & Video-MME Ledgers

All Gemma 4 E4B (103 LVBench JSONLs + `gemma4_diag5.json`) and Video-MME (900 9B JSONLs + 900 2B JSONLs) files are checksummed in [sha256_manifest_expansion.txt](sha256_manifest_expansion.txt) and summarized in [summary_gemma4_103.json](summary_gemma4_103.json) and [summary_vmme_9b_2b.json](summary_vmme_9b_2b.json).

| Suite | Model | Benchmark | Budget | Streams | Videos | Questions | Audit | SHA-256 Files |
|---|---|---|---:|---|---:|---:|---|---:|
| Gemma 4 E4B RC | `gemma-4-E4B-it` | LVBench | 8192 | 7 paired | 103 | 1549 | `bad=0, kv<=8192` | 104 |
| Video-MME 9B | `Qwen3.5-9B` | Video-MME | 8192 | 7 paired | 900 | 2700 | `bad=0, P=14, ovr=0` | 900 |
| Video-MME 2B | `Qwen3.5-2B` | Video-MME | 8192 | 7 paired | 900 | 2700 | `bad=0, P=14, ovr=0` | 900 |

## Issue #20 Upstream Handoff Raw Delivery

Executed on unmodified upstream `dev` (`0f23eb0`) in an isolated Python 3.10 environment (`torch==2.10.0+cu128`, `transformers==5.5.4`, `flash-attn==2.8.3`, `flash-linear-attention==0.5.2`), with 71/71 processes exiting `0` and all 392 output/log files recorded in `SHA256SUMS.txt`:

- **Delivery branch**: [cklxx/streaming_memory_training@handoff-results-2026-12-23](https://github.com/cklxx/streaming_memory_training/tree/handoff-results-2026-12-23) (head `c4bbdf6`)
- **Issue #20 report comment**: [RenaGao/streaming_memory_training#20 (comment)](https://github.com/RenaGao/streaming_memory_training/issues/20#issuecomment-8054848931)
- **Unblocked issues**: [Issue #5](https://github.com/RenaGao/streaming_memory_training/issues/5) (T003 9B main table `ovo-161`), [Issue #7](https://github.com/RenaGao/streaming_memory_training/issues/7) (T010 9B `.store.npz`)

| Job | Model | Scope | §6 Check | GPU-h | Commit |
|---|---|---|---|---:|---|
| Job 1 (`m161.py`) | Qwen3.5-9B | parts 12–31 / 62v | `missing: []` | 27.55 h | `f41c3b9` |
| Job 2 (`m173.py`) | Qwen3.5-9B | parts 23–39 / 47v | `missing: []` | 19.84 h | `752aa38` |
| Job 3 (`gemma3r.py`) | Gemma 4 E4B | `lvb20` + `lvb_full` / 103v | `missing: []` | 18.42 h | `e870012` |
| Audit manifest & checksums | All | 392 files | verified | – | `c4bbdf6` |
