"""Pilot analysis, preregistered in docs/SESSION_LOG.md (9458835). Criteria unchanged."""
import json, glob, sys
import numpy as np
rs=[]
for f in sorted(glob.glob('C:/tmp/pilot_g1-pilot-k*/out/results.json')):
    rs+=json.load(open(f))
json.dump(rs,open('runs/gs_pilot/pilot_results.json','w'),indent=1)
bad=[r['name'] for r in rs if r.get('error') or r.get('rc')!=0]
print('n runs',len(rs),'failed',bad)
envs={(tuple(r['gpu'] if isinstance(r['gpu'],list) else [r['gpu']]),r['env_torch'],r['env_cuda'],r['env_gsplat_commit']) for r in rs}
print('envs',envs)
rng=np.random.default_rng(0)
def sd(x): return float(np.std(x,ddof=1))
def boot(a,b,n=2000):
    out=[];
    for _ in range(n):
        s=sd(rng.choice(b,len(b)));f=sd(rng.choice(a,len(a)))
        out.append((s,f,f/s))
    o=np.array(out);return [np.percentile(o[:,i],[2.5,97.5]).round(4).tolist() for i in range(3)]
def run(rs,tag):
  ok=True
  for sc in ['room','counter']:
    fx=[r for r in rs if r['scene']==sc and r['name'].startswith(f'{sc}_fixed')]
    sf=[r for r in rs if r['scene']==sc and r['name'].startswith(f'{sc}_seed')]
    if len(fx)<2 or len(sf)<2: print(tag,sc,'insufficient',len(fx),len(sf));ok=False;continue
    p=lambda L,k:np.array([r[k] for r in L])
    s,f=sd(p(sf,'psnr')),sd(p(fx,'psnr'));ratio=f/s
    ci=boot(p(fx,'psnr'),p(sf,'psnr'))
    c1,c2=s>=0.1,ratio>=0.5;ok&=c1 and c2
    print(f"{tag} {sc}: n fixed {len(fx)} seed {len(sf)}; PSNR mean seed {p(sf,'psnr').mean():.4f} fixed {p(fx,'psnr').mean():.4f}")
    print(f"  seed std {s:.4f} CI{ci[0]}; fixed std {f:.4f} CI{ci[1]}; ratio {ratio:.3f} CI{ci[2]}; crit1 {c1} crit2 {c2}")
    for k in ['ssim','lpips']:
        print(f"  {k}: seed std {sd(p(sf,k)):.5f} fixed std {sd(p(fx,k)):.5f}")
    for nm,L in [('fixed',fx),('seed',sf)]:
        g=p(L,'num_GS') if 'num_GS' in L[0] else p(L,'n_gaussians')
        print(f"  GS {nm}: std {sd(g):.0f} min {g.min():.0f} max {g.max():.0f} mean {g.mean():.0f}")
    print('  distinct sha fixed',len({r['param_sha256'] for r in fx}),'of',len(fx))
  print(tag,'PROMISING' if ok else 'NOT promising')
run(rs,'ALL')
t4=[r for r in rs if 'T4' in str(r['gpu'])]
if len(t4)<len(rs): run(t4,'T4only')
