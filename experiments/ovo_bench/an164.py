"""ovo-164 analysis (2026-12-25): cost of scoring per 1-s chunk (T006), Qwen3.5-2B and 9B, 5 LVBench videos at the 0/25/50/75/100% points
of length, three streams timed chunk by chunk on one A100 80GB PCIe per model (m164.py): Full KV (nothing removed), Later-Use Memory, DeltaS
(our implementation). Per chunk: encode (forward of the chunk), score (later-use attention / state change), select (recent-window exit,
top-k, cache gather), peak GPU memory. Overhead = (score + select) / encode of the same stream (T006 §0: <= ~30% = not a weakness).
Check (T006 §5): the timed Later-Use stream keeps as many entries as the untimed runs of the same stream code (ovo-173 for 9B,
ovo-162 for 2B: old entries per store layer + prefix + recent window).
Usage: python3 an164.py [results/r164]"""
import json, glob, os, sys, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
D = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, 'results/r164')
UNTIMED = {'9B': ('results/r173/lvb', 'base'), '2B': ('results/r162/lvb', 'base')}
S = ('fullkv', 'base', 'DSorig'); LAB = {'fullkv': 'Full KV', 'base': 'Later-Use Memory', 'DSorig': 'DeltaS (ours)'}
for M in ('2B', '9B'):
    R = sorted((json.load(open(f)) for f in glob.glob(f'{D}/{M}/*.json')), key=lambda r: r['nC'])
    print(f'\n## Qwen3.5-{M}: {len(R)} videos, GPUs {sorted({r["gpu"] for r in R})}, jobs {sorted({r["job"] for r in R})}')
    print('videos (chunks):', [(r['video'], r['nC']) for r in R], '| vision encoding s:', [r['vision_sec'] for r in R],
          f'= {1000*sum(r["vision_sec"] for r in R)/sum(r["nC"] for r in R):.1f} ms per chunk')
    print('| stream | encode ms | score ms | select ms | total ms per chunk | overhead (score+select)/encode | peak GB (shortest .. longest video) | entries kept, longest video |')
    print('|---|---|---|---|---|---|---|---|')
    for s in S:
        pc = np.array([t for r in R for t in r[s]['per_chunk']])   # all chunks of the 5 videos, chunk-weighted
        e, sc, se = pc[:, 1].mean() * 1e3, pc[:, 2].mean() * 1e3, pc[:, 3].mean() * 1e3
        ov = f'{100*(sc+se)/e:.1f} %' if s != 'fullkv' else '-'
        print(f'| {LAB[s]} | {e:.1f} | {sc:.1f} | {se:.1f} | {e+sc+se:.1f} | {ov} | {R[0][s]["peak_gb"]:.1f} .. {R[-1][s]["peak_gb"]:.1f} | {R[-1][s]["kept_entries"]:,} |')
    print('per video, total ms per chunk (Full KV | Later-Use | DeltaS) and Later-Use / Full KV:')
    for r in R:
        t = {s: 1e3 * sum(r[s]['mean_sec']) for s in S}
        print(f"  {r['video']} {r['nC']} chunks ({r['nC']/60:.0f} min): {t['fullkv']:.1f} | {t['base']:.1f} | {t['DSorig']:.1f} | ratio {t['base']/t['fullkv']:.2f}; "
              f"Full KV last-chunk encode {1e3*r['fullkv']['per_chunk'][-1][1]:.0f} ms, peak {r['fullkv']['peak_gb']:.1f} GB")
    pc = np.array([t for t in R[-1]['base']['per_chunk']]); q = len(pc) // 10
    print(f'  Later-Use, longest video, first vs last tenth of chunks: encode {pc[:q,1].mean()*1e3:.1f} -> {pc[-q:,1].mean()*1e3:.1f} ms, '
          f'score {pc[:q,2].mean()*1e3:.1f} -> {pc[-q:,2].mean()*1e3:.1f} ms, select {pc[:q,3].mean()*1e3:.1f} -> {pc[-q:,3].mean()*1e3:.1f} ms')
    d, key = UNTIMED[M]; d = os.path.join(HERE, d); ok = []
    for r in R:
        f = os.path.join(d, r['video'] + '.jsonl')
        if not os.path.exists(f): ok.append((r['video'], 'no untimed file')); continue
        vr = [json.loads(l) for l in open(f)]; vr = [x for x in vr if x.get('kind') == 'video'][0]
        old = vr['old_per_layer'][key][0]
        ok.append((r['video'], r['base']['kept_entries'], old, r['base']['kept_entries'] - old))
    print('check: timed Later-Use entries in the first store layer vs untimed old entries (video, timed, untimed old, difference = prefix + recent window):', ok)
