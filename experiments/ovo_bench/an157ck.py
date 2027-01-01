"""m157ck analysis -> results/r157/an157_out.md when result files exist.

Same-budget comparison only: First-Impression (store) = base, Random = Brand, Recent = Brec,
and Bsub = selected --kv-algo method (default base = bitwise identical to stream100).
Every row vs base, video-clustered bootstrap (10,000, seed 0).
Prints nothing numeric when results/r157/lvb has no jsonl yet.
"""
import os, sys, json, glob, collections, argparse
B = os.environ.get('SMT_ROOT', os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))) + '/experiments/ovo_bench'
# Optional custom result dir (e.g. results/r157_vs_s8). Default remains results/r157.
# Accept either the parent (.../r157_vs_s8) or the lvb subdir (.../r157_vs_s8/lvb).
_ap = argparse.ArgumentParser(add_help=True)
_ap.add_argument('results_dir', nargs='?', default=os.environ.get('AN157_RESULTS', f'{B}/results/r157'))
_ap.add_argument('--debias', action='store_true',
                 help='Append optional MCQ slot-bias diagnostics (lsum, causal/LOO mean debiasing, and q_ens3 if logged).')
_ap.add_argument('--cal-alpha', type=float, default=0.6,
                 help='Scaling factor alpha for q_ens3 per-question neutral-option calibration (default 0.6).')
_args = _ap.parse_args()
_arg = _args.results_dir
if not os.path.isabs(_arg):
    _arg = os.path.join(B, _arg)
R = os.path.abspath(_arg)
if os.path.basename(R) == 'lvb':
    R = os.path.dirname(R)
files = sorted(glob.glob(f'{R}/lvb/*.jsonl'))
if not files:
    print(f'NO_RESULTS {R}/lvb: LVBench comparison has not been run. See m157.py. CPU unit tests: python kv_algo.py')
    sys.exit(0)
import numpy as np
Q, V = {}, {}
for f in files:
    for line in open(f):
        x = json.loads(line)
        if x.get('kind') == 'q': Q[x['id']] = x
        elif x.get('kind') == 'video': V[x['video']] = x
if not Q:
    print(f'NO_QUESTIONS in {len(files)} files under {R}/lvb')
    sys.exit(0)
ids = sorted(Q); vid = [Q[i]['video'] for i in ids]; am = lambda v: int(np.argmax(v))
KV_LAB = {
    'kv_merge': 'First-Impression + Key-merge',
    'vnorm': 'First-Impression × ||V||',
    'ada_budget': 'First-Impression + adaptive budget',
    'temporal_cov': 'First-Impression + temporal coverage',
    'visual_shared': 'First-Impression + visual-only shared KV',
}
kv_seen = []
for x in V.values():
    a = x.get('kv_algo') or (x.get('smoke') or {}).get('kv_algo')
    if a and a not in ('base', 'all') and a not in kv_seen:
        kv_seen.append(a)
bsub_lab = 'First-Impression (base)'
if len(kv_seen) == 1:
    bsub_lab = KV_LAB.get(kv_seen[0], f'First-Impression + {kv_seen[0]}')
elif len(kv_seen) > 1:
    bsub_lab = 'First-Impression + kv-algo (' + ', '.join(kv_seen) + ')'
ROWS = [('base', 'First-Impression (store)'), ('Brand', 'Random'), ('Brec', 'Recent'), ('Bsub', bsub_lab)]
# kv-smoke-all writes method names as logit keys instead of Bsub
smoke_keys = [k for k in KV_LAB if any(f'{k}@o0' in (Q[i].get('lg') or {}) for i in ids)]
if smoke_keys and not any(f'Bsub@o0' in (Q[i].get('lg') or {}) for i in ids):
    ROWS = [('base', 'First-Impression (store)')] + [(k, KV_LAB[k]) for k in smoke_keys]
need = [f'{k}@o{o}' for k, _ in ROWS for o in range(4)]
missing = [i for i in ids if any(s not in Q[i]['lg'] for s in need)]
if missing:
    raise SystemExit(f'missing scores for {len(missing)} questions (first id {missing[0]})')
def ok(i, k, o):
    v = Q[i]['lg'][f'{k}@o{o}']; return int(am(v) == (Q[i]['gt'] - o) % len(v))
def vec(k, OR): return np.array([np.mean([ok(i, k, o) for o in OR]) for i in ids])
def boot(d, n=10000):
    u = sorted(set(vid)); ix = {w: [j for j, z in enumerate(vid) if z == w] for w in u}; S = np.array([d[ix[w]].sum() for w in u]); r = np.random.default_rng(0)
    b = S[r.integers(0, len(u), (n, len(u)))].sum(1); return float(d.sum()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))
fm = lambda t: f'{t[0]:+.1f} [{t[1]:+.1f}, {t[2]:+.1f}]'
OUT = []; P = lambda *a: OUT.append(' '.join(str(x) for x in a))
title = 'm157ck same-budget kv retention'
if kv_seen:
    title = 'm157ck same-budget kv retention (' + ', '.join(kv_seen) + ')'
elif smoke_keys:
    title = 'm157ck same-budget kv retention smoke (' + ', '.join(smoke_keys) + ')'
P(f'# {title} (an157.py)\n')
P(f'Questions {len(ids)}; videos {len(V)}. Numbers below are counted from {R}/lvb only.\n')
for nm, OR in (('original option order', [0]), ('mean of 4 cyclic orders', [0, 1, 2, 3])):
    b0 = vec('base', OR); P(f'## {nm}\n')
    P('| read | correct | accuracy | difference vs First-Impression (store) [95% interval] |')
    P('|---|---:|---:|---|')
    for k, lab in ROWS:
        x = vec(k, OR); d = '–' if k == 'base' else fm(boot(x - b0))
        P(f'| {lab} | {x.sum():.1f} | {100 * x.sum() / len(ids):.2f}% | {d} |')
    P('')
if _args.debias:
    P('## Optional MCQ slot-bias diagnostics (inference-side, orthogonal to KV retention)\n')
    P('`lsum` and `causal_o0`/`LOO_o0` are applied identically to every row (including `base`) to separate true KV quality from MCQ position bias.\n')
    by_v = collections.defaultdict(list)
    for idx_q, qid in enumerate(ids):
        by_v[Q[qid]['video']].append(idx_q)
    v_order = sorted(by_v)

    def _lsum_vec(k):
        out = np.zeros(len(ids), dtype=np.float64)
        for j, qid in enumerate(ids):
            tot = np.zeros(4, dtype=np.float64)
            for o in range(4):
                lg = Q[qid]['lg'][f'{k}@o{o}']
                for orig in range(4):
                    tot[orig] += lg[(orig - o) % 4]
            out[j] = 1.0 if am(tot) == Q[qid]['gt'] else 0.0
        return out

    def _o0_bias_vec(k, mode):
        v_sum = {v: np.sum([Q[ids[j]]['lg'][f'{k}@o0'] for j in by_v[v]], axis=0) for v in v_order}
        v_cnt = {v: len(by_v[v]) for v in v_order}
        tot_s = sum(v_sum.values()); tot_c = sum(v_cnt.values())
        vb = {}
        if mode == 'loo':
            for v in v_order:
                m = (tot_s - v_sum[v]) / max(1, tot_c - v_cnt[v])
                vb[v] = m - m.mean()
        else:
            cs = np.zeros(4, dtype=np.float64); cc = 0
            for v in v_order:
                vb[v] = (cs / cc - (cs / cc).mean()) if cc > 0 else np.zeros(4, dtype=np.float64)
                cs = cs + v_sum[v]; cc += v_cnt[v]
        out = np.zeros(len(ids), dtype=np.float64)
        for j, qid in enumerate(ids):
            b = vb[Q[qid]['video']]
            gt = Q[qid]['gt']
            out[j] = np.mean([int(am(np.asarray(Q[qid]['lg'][f'{k}@o{o}']) - b) == (gt - o) % 4) for o in range(4)])
        return out

    def _qens_for(qid, k):
        row = Q[qid]
        qc = (row.get('q_cal') or {}).get(k)
        if isinstance(qc, dict) and all(t in qc for t in ('na', 'opt', 'emp')):
            arr = (np.asarray(qc['na'], float) + np.asarray(qc['opt'], float) + np.asarray(qc['emp'], float)) / 3.0
            return arr - arr.mean()
        if k == 'Bsub' and all(f'q_cal_{t}' in row for t in ('na', 'opt', 'emp')):
            arr = (np.asarray(row['q_cal_na'], float) + np.asarray(row['q_cal_opt'], float) + np.asarray(row['q_cal_emp'], float)) / 3.0
            return arr - arr.mean()
        return None

    b_ls = _lsum_vec('base'); b_cs = _o0_bias_vec('base', 'causal'); b_lo = _o0_bias_vec('base', 'loo')
    P('| read | `lsum` (Δ vs base) | `causal_o0` 4-cyc (Δ vs debiased base) | `LOO_o0` 4-cyc (Δ vs debiased base) |')
    P('|---|---:|---:|---:|')
    for k, lab in ROWS:
        ls = _lsum_vec(k); cs = _o0_bias_vec(k, 'causal'); lo = _o0_bias_vec(k, 'loo')
        d_ls = '–' if k == 'base' else fm(boot(ls - b_ls))
        d_cs = '–' if k == 'base' else fm(boot(cs - b_cs))
        d_lo = '–' if k == 'base' else fm(boot(lo - b_lo))
        P(f'| {lab} | {ls.sum():.1f} ({d_ls}) | {cs.sum():.2f} / {100*cs.sum()/len(ids):.2f}% ({d_cs}) | {lo.sum():.2f} / {100*lo.sum()/len(ids):.2f}% ({d_lo}) |')
    P('')
    cal_rows = [(k, lab) for k, lab in ROWS if all(_qens_for(qid, k) is not None for qid in ids)]
    if cal_rows:
        alp = float(_args.cal_alpha)
        cal_vecs = {}
        cal_a0 = {}
        for k, _ in cal_rows:
            cal_v = np.zeros(len(ids), dtype=np.float64)
            a0 = 0
            for j, qid in enumerate(ids):
                b = alp * _qens_for(qid, k)
                gt = Q[qid]['gt']
                preds = [am(np.asarray(Q[qid]['lg'][f'{k}@o{o}']) - b) for o in range(4)]
                if preds[0] == 0:
                    a0 += 1
                cal_v[j] = np.mean([int(preds[o] == (gt - o) % 4) for o in range(4)])
            cal_vecs[k] = cal_v
            cal_a0[k] = a0
        has_base_cal = 'base' in cal_vecs
        P(f'### Per-question neutral-option calibration (`q_ens3@{alp:g}`, zero labels, zero option rotation)\n')
        if has_base_cal:
            P('| read | raw 4-cyc | `q_ens3` 4-cyc (acc) | Δ vs own raw [95% CI] | Δ vs calibrated base [95% CI] | `A0` (%) |')
            P('|---|---:|---:|---|---|---:|')
        else:
            P('| read | raw 4-cyc | `q_ens3` 4-cyc (acc) | Δ vs own raw [95% CI] | `A0` (%) |')
            P('|---|---:|---:|---|---:|')
        for k, lab in cal_rows:
            raw_v = vec(k, [0, 1, 2, 3])
            cal_v = cal_vecs[k]
            a0 = cal_a0[k]
            if has_base_cal:
                d_cb = '–' if k == 'base' else fm(boot(cal_v - cal_vecs['base']))
                P(f'| {lab} | {raw_v.sum():.2f} | {cal_v.sum():.2f} ({100*cal_v.sum()/len(ids):.2f}%) | {fm(boot(cal_v - raw_v))} | {d_cb} | {a0} ({100*a0/len(ids):.1f}%) |')
            else:
                P(f'| {lab} | {raw_v.sum():.2f} | {cal_v.sum():.2f} ({100*cal_v.sum()/len(ids):.2f}%) | {fm(boot(cal_v - raw_v))} | {a0} ({100*a0/len(ids):.1f}%) |')
        P('')
sm = [x.get('smoke') for x in V.values() if x.get('smoke')]
P('Smoke check on the first video of a job: ' + json.dumps(sm[:1]))
if V:
    med = sorted(V)[len(V) // 2]
    P('Stored entries per layer on one video (' + med + '): ' + json.dumps(V[med].get('old_per_layer')))
    subs = [x.get('subject') for x in V.values() if x.get('subject')]
    if subs:
        P('Subject tracker on the last finished video: ' + json.dumps(subs[-1]))
    kvs = [x.get('kv_stats') or (x.get('smoke') or {}).get('kv_stats') for x in V.values()]
    kvs = [s for s in kvs if s]
    if kvs:
        P('KV-algo stats on the last finished video: ' + json.dumps(kvs[-1], default=str))
P(f'Total single-video time {sum(x.get("total", 0.0) for x in V.values()) / 3600:.2f} hours')
os.makedirs(R, exist_ok=True)
_out_name = 'an157_debias_out.md' if _args.debias else 'an157_out.md'
open(f'{R}/{_out_name}', 'w').write('\n'.join(OUT) + '\n')
print('\n'.join(OUT))
