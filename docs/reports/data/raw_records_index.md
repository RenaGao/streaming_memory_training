# 原始记录与校验索引

## 33 组全量 Qwen3.5-9B 评测账本

全部 33 组独立运行（35 个方法入口）均在完整 LVBench（103 视频、1,549 题、`P=14`、零超支）上完成，3,399 份原始 JSONL 逐文件 SHA-256 见 [sha256_manifest_33runs.txt](sha256_manifest_33runs.txt)（聚合指标见 [summary_q9b_103.json](summary_q9b_103.json)）。

| 方法 ID | 运行目录 | 层级 | 预算 | 视频数 | 题数 | `o0` | `4-cyc` | `lsum` | SHA-256 份数 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `q9b_qonly` | `q9b_qonly` | no_lu | 0 | 103 | 1549 | 27.11% | 28.87% | 29.31% | 103 |
| `q9b_fullkv` | `q9b_fullkv` | no_lu | -1 | 103 | 1549 | 61.07% | 61.30% | 63.91% | 103 |
| `q9b_deltas_8k` | `q9b_deltas_8k` | no_lu | 8192 | 103 | 1549 | 46.87% | 47.93% | 50.03% | 103 |
| `q9b_rec_8k` | `q9b_base_8k` | no_lu | 8192 | 103 | 1549 | 37.83% | 39.54% | 40.99% | 103 |
| `q9b_rand_8k` | `q9b_base_8k` | no_lu | 8192 | 103 | 1549 | 48.29% | 48.92% | 52.16% | 103 |
| `q9b_rec_vis_8k` | `q9b_rec_vis_8k` | no_lu | 8192 | 103 | 1549 | 38.80% | 39.40% | 40.80% | 103 |
| `q9b_rand_vis_8k` | `q9b_rand_vis_8k` | no_lu | 8192 | 103 | 1549 | 47.39% | 48.97% | 50.74% | 103 |
| `q9b_rec_4k` | `q9b_rec_4k` | no_lu | 4096 | 103 | 1549 | 37.38% | 38.40% | 39.90% | 103 |
| `q9b_rand_4k` | `q9b_rand_4k` | no_lu | 4096 | 103 | 1549 | 44.67% | 44.80% | 48.03% | 103 |
| `q9b_rec_2k` | `q9b_rec_2k` | no_lu | 2048 | 103 | 1549 | 36.28% | 36.80% | 38.73% | 103 |
| `q9b_rand_2k` | `q9b_rand_2k` | no_lu | 2048 | 103 | 1549 | 41.06% | 41.09% | 43.38% | 103 |
| `q9b_base_8k` | `q9b_base_8k` | lu_base | 8192 | 103 | 1549 | 57.00% | 56.89% | 58.10% | 103 |
| `q9b_base_4k` | `q9b_base_4k` | lu_base | 4096 | 103 | 1549 | 53.91% | 54.00% | 56.29% | 103 |
| `q9b_base_2k` | `q9b_base_2k` | lu_base | 2048 | 103 | 1549 | 49.64% | 49.56% | 52.42% | 103 |
| `q9b_vs_s8_8k` | `q9b_vs_s8_8k` | ours | 8192 | 103 | 1549 | 57.20% | 57.07% | 59.85% | 103 |
| `q9b_gate_vn_8k` | `q9b_gate_vn_8k` | ours | 8192 | 103 | 1549 | 56.68% | 57.07% | 59.91% | 103 |
| `q9b_gvn_sn05_8k` | `q9b_gvn_sn05_8k` | ours | 8192 | 103 | 1549 | 56.81% | 57.31% | 59.91% | 103 |
| `q9b_vs_s8_4k` | `q9b_vs_s8_4k` | ours | 4096 | 103 | 1549 | 53.45% | 54.23% | 57.13% | 103 |
| `q9b_gate_vn_4k` | `q9b_gate_vn_4k` | ours | 4096 | 103 | 1549 | 55.97% | 54.95% | 57.20% | 103 |
| `q9b_gvn_sn05_4k` | `q9b_gvn_sn05_4k` | ours | 4096 | 103 | 1549 | 55.20% | 55.16% | 56.81% | 103 |
| `q9b_vs_s8_2k` | `q9b_vs_s8_2k` | ours | 2048 | 103 | 1549 | 49.77% | 50.48% | 52.42% | 103 |
| `q9b_gate_vn_2k` | `q9b_gate_vn_2k` | ours | 2048 | 103 | 1549 | 49.52% | 50.98% | 52.94% | 103 |
| `q9b_gvn_sn05_2k` | `q9b_gvn_sn05_2k` | ours | 2048 | 103 | 1549 | 50.03% | 50.97% | 53.32% | 103 |
| `q9b_sall_8k` | `q9b_sall_8k` | ablate | 8192 | 103 | 1549 | 56.81% | 57.30% | 60.04% | 103 |
| `q9b_base_nv0_8k` | `q9b_base_nv0_8k` | ablate | 8192 | 103 | 1549 | 56.42% | 57.47% | 59.07% | 103 |
| `q9b_sink23_8k` | `q9b_sink23_8k` | ablate | 8192 | 103 | 1549 | 57.07% | 57.20% | 59.39% | 103 |
| `q9b_gate_only_8k` | `q9b_gate_only_8k` | ablate | 8192 | 103 | 1549 | 56.68% | 56.88% | 58.62% | 103 |
| `q9b_vnorm_only_8k` | `q9b_vnorm_only_8k` | ablate | 8192 | 103 | 1549 | 56.81% | 56.92% | 60.04% | 103 |
| `q9b_snorm10_8k` | `q9b_snorm10_8k` | ablate | 8192 | 103 | 1549 | 56.55% | 56.84% | 59.07% | 103 |
| `rc_delim_sall_8k` | `rc_delim_sall_8k` | stage2 | 8192 | 103 | 1549 | 56.88% | 57.38% | 59.65% | 103 |
| `rc_asym_l3_8k` | `rc_asym_l3_8k` | stage2 | 8192 | 103 | 1549 | 56.68% | 57.34% | 59.33% | 103 |
| `rc_kfskel20_asym_8k` | `rc_kfskel20_asym_8k` | stage2 | 8192 | 103 | 1549 | 56.23% | 56.76% | 59.72% | 103 |
| `rc_delim_asym_skel15_8k` | `rc_delim_asym_skel15_8k` | stage2 | 8192 | 103 | 1549 | 56.62% | 57.30% | 59.52% | 103 |
| `rc_delim_sall_4k` | `rc_delim_sall_4k` | stage2 | 4096 | 103 | 1549 | 53.13% | 54.29% | 56.55% | 103 |
| `rc_delim_sall_2k` | `rc_delim_sall_2k` | stage2 | 2048 | 103 | 1549 | 49.97% | 50.86% | 52.49% | 103 |

## Issue #20 上游交接原始交付记录

基于未修改上游 `dev`（`0f23eb0`）与独立 Python 3.10 环境（`torch==2.10.0+cu128`、`transformers==5.5.4`、`flash-attn==2.8.3`、`flash-linear-attention==0.5.2`）完成，共 71 进程全部 `exit 0`、392 份文件逐一写入 `SHA256SUMS.txt`：

- **交付分支**：[cklxx/streaming_memory_training@handoff-results-2026-12-23](https://github.com/cklxx/streaming_memory_training/tree/handoff-results-2026-12-23)（head `c4bbdf6`）
- **Issue #20 回传评论**：[RenaGao/streaming_memory_training#20 (comment)](https://github.com/RenaGao/streaming_memory_training/issues/20#issuecomment-8054848931)
- **关联阻塞单**：[Issue #5](https://github.com/RenaGao/streaming_memory_training/issues/5)（T003 9B 主表 `ovo-161`）、[Issue #7](https://github.com/RenaGao/streaming_memory_training/issues/7)（T010 9B `.store.npz`）

| 交接任务 | 模型 | 分片与视频 | §6 校验 | 耗时 | 提交 |
|---|---|---|---|---:|---|
| Job 1 (`m161.py`) | Qwen3.5-9B | parts 12–31 / 62v | `missing: []` | 27.55 h | `f41c3b9` |
| Job 2 (`m173.py`) | Qwen3.5-9B | parts 23–39 / 47v | `missing: []` | 19.84 h | `752aa38` |
| Job 3 (`gemma3r.py`) | Gemma 4 E4B | `lvb20` + `lvb_full` / 103v | `missing: []` | 18.42 h | `e870012` |
| 审计清单与校验和 | 全部 | 392 文件 | 全部通过 | – | `c4bbdf6` |
