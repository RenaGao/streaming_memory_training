# Review of m161.py / m161s.slurm / m161.slurm (ovo-161, T003), 2026-12-11, independent reviewer

**Verdict: ready after fixes.** Nothing blocking. One should-fix: the self-donor smoke check cannot detect errors in re-rotation.

What I checked and found correct:
- `diff m156.py m161.py`: the four streams are unchanged. stream150 differs only by line 155 (it also returns `otok`/`rtok`, read-only).
  The 'rand', 'recent' and 'deltas' branches are byte-identical to m156.
- 9B layout: FULL comes from `config.layer_types` (memc.py:15) and NL = len(FULL) (m100lib:10). So FACL defaults to [2,2,2,2,0,0,0,0]
  (layers 3/7/11/15 at 2x). NKV is read from the cache shape and NL8 = len(FULL), so nothing is hard-coded for 2B. Per chunk, the
  total over the 8 layers is 8·(P + recent) + 4·2·base = 8·nsched, which averages 8,192 per layer. WN = 1,024. DeltaS asserts
  24 linear layers (line 95).
- The `other` read matches ovo_stream4 `other_store`: top-n per (layer, KV head) by score, sorted by token id, and mapped onto own
  stored positions in time order. The shift is `tgt - pd`, so keys move from donor positions to own positions (rot_keys = "old+delta").
  Prefix and recent window are sliced from the own cache. DeltaNet state is restored by qpass. read_other restores the cache in `finally`.
- Donor choice: vids are in longest-first order, so the donor is normally at least as long and `nd == n`.
- Resume: one jsonl per video, written last with .tmp + os.replace. Donor and store.npz also use os.replace. need_donor re-streams a
  missing donor. Cleanup runs only after all jsonl files and the first video's other.jsonl exist. Smoke writes to `results/r161_smoke/`.
- `stream150_base_eq_stream100` compares keys and values of all 8 layers against the library stream100, so it can fail.
  `C_zero_bias_eq_base` runs after both self/other reads, so it also tests that the cache was restored.

## Should fix
1. **m161.py:197-201, 240-241: `other_self_eq_base` cannot detect errors in re-rotation or time mapping.** With the own store as donor,
   every entry is taken (`nd == n`), the order is the identity, and `tgt - pd` is exactly 0. rot_keys with a zero shift is exact
   (cos=1, sin=0, one bf16 cast of a bf16 value), so the check passes 3/3 whether the shift is right or wrong. Swapped sign
   (`pd - tgt`), donor positions taken from the wrong S, or a wrong mrope component would all still pass. The check does test slicing
   (P_, n, recent window), the disk round trip, set_kv and the restore, but not "re-rotated to own positions".
   Fix: add a shifted self-donor read on the first video. Load the own donor, add a constant Δ (e.g. 500 on all 3 components) to
   `d['pos'][j]`, and pre-rotate `d['K'][j]` by +Δ with rot_keys. The other read must then match base up to bf16 rounding. Pass if
   argmax agrees on 3/3 and max |logit diff| is below ~0.05. Bitwise equality is impossible after two roundings. A wrong sign rotates
   by 2Δ and fails.

## Minor
2. **m161.py:155, 213-220, 231, 258: an unlisted change (T010).** `store_chunks` writes `<video>.store.npz` with the chunk index of
   every kept entry, for all four streams. It is read-only and does not change any stream, but the docstring and ticket §5 do not list
   it. Add one line to both.
3. **m161.py:279: a part with only one video gets no `other` read, without any warning.** With 103 videos over 32 longest-first parts
   this is unlikely but not checked. Fix: if `len(vids) == 1`, use the previous part's first video as donor, or print a WARN line so
   the report can count the missing questions.
4. **m161.py:285-288: other.jsonl drops fields.** It has no `task`/`gt` (the analysis must join on id with `<v>.jsonl`). It also has
   no `[n, nd]` info, which the main loop keeps in SM['other_n'] (line 243). `restream_base_eq` is recorded but not asserted: print a
   WARN if it is below len(qs), because the other read of that video then runs on a different store.
5. **m161.py:242: if the donor file is missing, the other read is skipped silently** (os.path.exists guard). need_donor should make it
   present. Add an else-branch that prints a WARN so the analysis does not count fewer questions without knowing.
6. **m161.py:290-293: smoke donors are never removed** (the `not args.smoke` guard), leaving about 0.3 GB in r161_smoke/donor. Delete
   it by hand after the smoke check. Donors in a part that fails partway also stay; the peak is about 103 × 0.3 ≈ 30 GB, which is fine.
7. **m161.slurm:4, 11: L40S partitions and run time.** At the ticket's rate, a part is about 1.3 GPU-h of streams. On top of that come
   the first video's stream100 reference, the extra base re-stream at the end, and the 4-order other/self reads: about 1.7 h on an
   A100. m156 ran 71 of its videos on L40S. If L40S is about 1.5–2× slower, the longest parts get close to 3.5 h. A timeout is not
   requeued, but resume makes resubmission cheap. Either drop the L40S partitions or plan for a resubmit. Memory is not a risk: two
   ~8k-entry caches plus about 0.25 GB of donor on GPU, and the same host-side input building as m156, with 120G set
   (below the a100-short cap, so the job is not moved to the long queue; the ticket's 160 GB is not needed).
8. **m161.py:16-24:** the inherited m156 docstring still says "6 layers, 3/7/11 at 2x". Harmless, but a reader may take it as the 9B layout.
9. **m161s.slurm / m161.slurm `-o`:** `results/r161/logs` must exist before sbatch (the ticket says so). Under punim0478, `-o` must be
   overridden, because the default log path is punim2888.
