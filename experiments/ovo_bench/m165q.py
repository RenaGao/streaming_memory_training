"""ovo-165 question file: LongVideoBench validation (lvb_val.json, 1,337 MC, 753 videos) in the vmme_stream.jsonl format.
Questions are asked at the video end (offline protocol, no subtitles). realtime = min(json duration, frames / fps)."""
import json, os
from decord import VideoReader, cpu
D = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/data/longvideobench'
src = json.load(open(f'{D}/lvb_val.json'))
TRACK = {15: '8-15s', 60: '15-60s', 600: '3-10min', 3600: '15-60min'}
meta = {}
for vp in sorted({q['video_path'] for q in src}):
    vr = VideoReader(f'{D}/videos/{vp}', ctx=cpu(0)); h, w = vr[0].shape[:2]
    meta[vp] = dict(fps=float(vr.get_avg_fps()), n=len(vr), w=int(w), h=int(h)); del vr
rows = []
for i, q in enumerate(src):
    m = meta[q['video_path']]; dur_frames = m['n'] / m['fps']
    rows.append(dict(id=i, qid=q['id'], task=q['question_category'], level=q['level'], track=TRACK[q['duration_group']],
                     topic=q['topic_category'], video=f"{D}/videos/{q['video_path']}", video_rel=q['video_path'][:-4],
                     realtime=min(float(q['duration']), dur_frames), duration=float(q['duration']), duration_frames=dur_frames,
                     fps=m['fps'], w=m['w'], h=m['h'], question=q['question'], options=list(q['candidates']), gt=int(q['correct_choice'])))
assert all(0 <= r['gt'] < len(r['options']) for r in rows)
with open(f'{D}/lvb_stream.jsonl', 'w') as fo:
    for r in rows: fo.write(json.dumps(r) + '\n')
import collections
print('rows', len(rows), 'videos', len(meta), 'options', dict(collections.Counter(len(r['options']) for r in rows)))
print('tracks', dict(collections.Counter(r['track'] for r in rows)))
gap = sorted(abs(r['duration'] - r['duration_frames']) for r in rows); print('json vs frame duration |diff| s: median', round(gap[len(gap)//2], 2), 'max', round(gap[-1], 2))
print('fps range', round(min(m['fps'] for m in meta.values()), 2), round(max(m['fps'] for m in meta.values()), 2), '| wxh examples', list({(m['w'], m['h']) for m in meta.values()})[:5])
