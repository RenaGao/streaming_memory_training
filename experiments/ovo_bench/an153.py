"""Table for m153.py -> results/r153/an153_out.md: Video-MME without subtitles, Qwen3.5-2B, original option order, paired video-clustered bootstrap
(10,000 draws, seed 0). r0 = the method."""
import os, json,glob,collections,numpy as np
B=os.environ.get('SMT_ROOT', os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))) + '/experiments/ovo_bench/results'; OUT=[]; P=lambda *a: OUT.append(' '.join(str(x) for x in a))
Q={}; V={}
for f in glob.glob(B+'/r153/vmme/*.jsonl'):
    for l in open(f):
        x=json.loads(l)
        if x.get('kind')=='q': Q[x['id']]=x
        elif x.get('kind')=='video': V[x['video']]=x
NB=0
for f in glob.glob(B+'/r153/vmme_b/*.jsonl'):
    for l in open(f):
        x=json.loads(l)
        if x.get('kind')=='q': Q[x['id']]['lg'].update(x['lg']); NB+=1
R=[('full','Full KV (no limit, reference)'),('Brec','Recent'),('Brand','Random'),('r0','The method')]
ids=sorted(Q); assert all(k+'@o0' in Q[i]['lg'] for i in ids for k,_ in R)
ok=lambda i,k:int(np.argmax(Q[i]['lg'][k+'@o0'][:Q[i]['n_opt']])==Q[i]['gt'])
M={k:np.array([ok(i,k) for i in ids]) for k,_ in R}; tr=np.array([Q[i]['track'] for i in ids]); vid=[Q[i]['video'] for i in ids]
def boot(d,sel):
    vv=[vid[j] for j in np.where(sel)[0]]; dd=d[sel]; u=sorted(set(vv)); ix=collections.defaultdict(list)
    for j,w in enumerate(vv): ix[w].append(j)
    S=np.array([dd[ix[w]].sum() for w in u]); b=S[np.random.default_rng(0).integers(0,len(u),(10000,len(u)))].sum(1)
    return f'{int(dd.sum()):+d} [{np.percentile(b,2.5):+.0f}, {np.percentile(b,97.5):+.0f}]'
P(f'# Video-MME (no subtitles), Qwen3.5-2B, M = 8,192\n'); P(f'Questions {len(ids)}; videos {len(V)}; questions from the rerun of Recent / Random {NB}; GPU: '+', '.join(f'{g} {n}' for g,n in collections.Counter(x['gpu'].replace('NVIDIA ','') for x in V.values()).items())+'\n')
for name,sel in (('All',np.ones(len(ids),bool)),('Long (30-60 min)',tr=='long'),('Medium (4-15 min)',tr=='medium'),('Short (under 2 min)',tr=='short')):
    P(f'## {name}: {sel.sum()} questions\n'); P('| Row | Correct | Accuracy | Difference to the method [95% CI] |'); P('|---|---|---|---|')
    for k,lab in R: P(f'| {lab} | {M[k][sel].sum()} | {100*M[k][sel].mean():.2f}% | {"–" if k=="r0" else boot(M[k]-M["r0"],sel)} |')
    P('')
P(f'Sum of per-video times {sum(x["total"] for x in V.values())/3600:.2f} h (without the rerun)')
open(B+'/r153/an153_out.md','w').write('\n'.join(OUT)+'\n'); print('\n'.join(OUT))
