# Review of m170.py / m170.slurm (ovo-170, T016 step 2), 2026-12-10, independent reviewer

There is **one blocking issue**: run time. The capture itself is correct. I checked these points and found them correct: the GQA mapping
(query head h*rep+r reads KV head h, the same as repeat_kv, att_ and attn90); the causal mask (nc = nk - nq, and `j > nc + i` is the
same mask as attn90); scaling taken from kw, as attn90 does; capture only on layers 3/7/11 (absolute layer_idx, asserted) and only
during the original-order read; nothing changed in place and no random numbers drawn; TRN['calls'] still counts, because attn170
calls attn90; .tmp + os.replace, and resume on the jsonl, which is written last; the same 20 videos as m166 (same PICK code and
same file stem).

1. **Blocking — m170.py:59, stream100 with full KV is quadratic in time.** With facl=[1]*6, every chunk runs att_ in all 6 layers over the
   whole cache (m100lib:31-32). att_ makes a repeat_interleave copy and a float32 copy of K, about 25 KB per cached token per layer.
   Summed over 7,200 chunks of a 2-h video, that is about 400 TB of memory traffic, or tens of GPU-hours for one video. The other cost
   is per-chunk attention in fwd over the full cache. The 3-h job hits the time limit, gets requeued and starts the same video again
   with no end. The shortest-video smoke run cannot show this. Fix: build the cache with `m90lib.full_encode(S, VCc)` (48-chunk
   prefill, as m115a / ovo-115 full KV on LVBench). It has no removals by construction and the columns are token order, so keep only
   the length check. If the streamed cache is required, time it on the longest PICK video first.
2. **Should fix — m170.py:43,71,78, rows_sum_ok is always true.** Rows of a float32 softmax always sum to 1. A wrong scaling, mask
   or head mapping would pass. Fix: on the first video, compute `o_h = a_ @ value[0,h].float()` and compare it with the output of
   `_att_prev` for query heads h*rep..h*rep+rep-1. That output is (1,nq,Hq,d) after transpose. Pass if the relative error is
   below about 1e-2 (bf16).
3. **Should fix — m170.py:61-62,78, T_eq_t009_log passes when the log file is missing** (`is not False` accepts None). Report 166
   puts r166 under punim0478/bryan/smt_dev, but the slurm default SMT_ROOT is punim2888, so this check is most likely skipped.
   Fix: fail on None, or pass the T009 directory as an argument. Better still, compare the whole `cell` array (VTOK cell index,
   -1 for text, rebuilt from S['ids'] as in m166:53-54), not only its length.
4. **Minor — m170.py:41-42, _qcap peak memory.** At about 860k columns, with rep 4 and about 200 suffix tokens, s_, the masked copy
   and the softmax each take about 2.7 GB. On top of the full cache (about 10 GB) and qpass's repeat_kv K/V (about 7 GB), that should
   fit on 48 GB. Using `masked_fill_` in place, or looping over the rep query heads, saves about 5 GB. Check gb_peak on the longest
   video if an L40S is used.
5. **Minor — m170.py:51, FIRST is True in every array task,** so each part's first video does one extra read per question (m166
   ran it in part 0 only). This costs time only.
6. **Minor — m170.slurm:14,25,** `-o .../r170/logs` must exist before sbatch, because the mkdir inside the script runs too late. Smoke
   logs also go to r170/logs.
7. **Minor — m170.py:70,** float16 per-token columns lose precision below 6e-5 (subnormal range). This does not matter for top-1%
   or share measures. Use float32 if an170 sums many tiny columns.

These do not affect comparability with the T009 log and an169: column c = token c including the 14 prefix tokens, and the npz stem
is the video id.
