"""Headroom check: improve the centre cross by local search with the simulator, 32 vs 128 planning fires, score on 200 new fires."""
from unknown_ignition import *
from multiprocessing import get_context
def climb(p,sc,r,n):
    p=p.copy(); b=cost(draw(p),sc)
    for i in range(n):
        q=p.copy(); k=r.integers(K)
        u=r.random()
        if u<.6: q[k,:2]+=r.integers(-4,5,2)
        elif u<.8: q[k]=[r.integers(0,G-5),r.integers(0,G-5),r.integers(0,2)]
        else: q[:,:2]+=r.integers(-3,4,2)
        q[:,:2]=np.clip(q[:,:2],0,G-1); c=cost(draw(q),sc)
        if c<b: p,b=q,c
    return p,b
def job(seed):
    l=land(seed); r=np.random.default_rng(seed+10**6); test=scen(l,r,200); o={'none':cost(np.zeros((G,G),bool),test)}
    h=heur(l); 
    for k,p in h.items(): o[k]=cost(draw(p),test)
    for n,ev in((32,600),(128,300)):
        sc=scen(l,r,n); t=time.time(); p,b=climb(h['centre cross'],sc,r,ev); o[f't_{n}']=time.time()-t
        o[f'cross + local search, {n} fires']=cost(draw(p),test); o[f'  (its own planning score {n})']=b
    return o
if __name__=='__main__':
    with get_context('spawn').Pool(4) as p: R=p.map(job,range(100,112),chunksize=1)
    n=np.array([r['none'] for r in R])
    for k in R[0]:
        x=np.array([r[k] for r in R]); print('%-34s'%k, ('%.1f s'%np.median(x)) if k[:2]=='t_' else '%.1f%% (sd %.1f)'%((100*(1-x/n)).mean(),(100*(1-x/n)).std()))
