"""What caps the score? all with exact fast simulator."""
import os,sys; sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','fbjepa'))
import numpy as np, torch, time
from multiprocessing import get_context
from fastsim import burned_cells
from layouts import render, rule_of_thumb, random_params
from planner import cem_plan
BOX=lambda r: torch.tensor([[[-r,-r,0],[-r,r,0],[-r,-r,1],[r,-r,1]]])
class S:
    def __init__(s,sp,ign): s.sp,s.ign=sp,ign
    def start(s,o): pass
    def __call__(s,ms): return torch.tensor([float(burned_cells(s.sp,m.numpy(),s.ign)) for m in ms])
def job(a):
    sp,ign,nb,wd,l,fast=a; torch.set_num_threads(1); ign=(int(ign[0]),int(ign[1])); f=S(sp,ign); o={}
    o['none']=burned_cells(sp,np.zeros((64,64)),ign); assert o['none']==nb
    o['random']=f(render(random_params(np.random.default_rng(l)),ign))[0].item()
    o['rule_hv']=f(render(rule_of_thumb(ign,wd,straight=True),ign))[0].item()
    bs=f(render(torch.cat([BOX(r) for r in range(1,8)]),ign)).numpy()
    for r in range(1,8): o[f'box{r}']=bs[r-1]
    o['best_of_7_boxes']=bs.min()
    t=time.time(); m,b,e,_=cem_plan(f,None,ign,seed=l); o['sim_cem']=b; o['t_cem']=time.time()-t
    if not fast:
        o['sim_cem_big']=min(cem_plan(f,None,ign,seed=l*10+k,pop=500,elites=30,iters=15,patience=5)[1] for k in range(2))
        o['big_or_box']=min(o['sim_cem_big'],o['best_of_7_boxes'])
    return o
if __name__=='__main__':
    name,n,fast=sys.argv[1],int(sys.argv[2]),len(sys.argv)>3
    z=np.load(f'{name}.npz'); d={k:z[k] for k in z.files}; jobs=[(d['speed'][i],d['ign'][i],d['nb'][i],float(d['wd'][i]),int(d['id'][i]),fast) for i in range(n)]
    with get_context('spawn').Pool(4) as p: R=p.map(job,jobs,chunksize=2)
    nb=np.array([r['none'] for r in R]); rng=np.random.default_rng(0)
    for k in R[0]:
        x=np.array([r[k] for r in R])
        if k[0]=='t': print('%-16s median %.2f s'%(k,np.median(x))); continue
        red=100*(1-x/nb); bt=red[rng.integers(n,size=(5000,n))].mean(1)
        print('%-16s %5.1f [%5.1f,%5.1f] median burned %4.0f'%(k,red.mean(),*np.percentile(bt,[2.5,97.5]),np.median(x)))
    np.save(f'cap_{name}.npy',R,allow_pickle=True)
