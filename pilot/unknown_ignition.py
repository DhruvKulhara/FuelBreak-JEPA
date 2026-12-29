"""Pilot: robust fuel breaks. Unknown ignition, smooth hills, mixed fuels, lines that fully stop fire."""
import os,sys,logging,time; sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','fbjepa')); logging.disable(50)
import numpy as np
from numba import njit
from scipy.ndimage import gaussian_filter
from fastsim import DX,DY
from simfire.world.rothermel import compute_rate_of_spread as ros
from simfire.world import presets as P
G=64; CELL=100.; DT=0.5; MIN=120; K=8; L=15
FU=[P.Chaparral,P.TallGrass,P.Brush,P.TimberLitterUnderstory,P.ShortGrass]
def grf(rng,s): z=gaussian_filter(rng.normal(size=(G,G)),s,mode='reflect'); return (z-z.min())/(z.max()-z.min())
def land(seed):
    r=np.random.default_rng(seed)
    elev=(.75*grf(r,8)+.25*grf(r,3))*r.uniform(100,1200)
    fuel=np.argmax([grf(r,5) for _ in FU],0)
    return dict(elev=elev,fuel=fuel,M=r.uniform(.04,.10),ws=r.uniform(3,12),wd=r.uniform(0,360))
def table(l,ws,wd):
    ys,xs=(a.ravel() for a in np.mgrid[0:G,0:G]); f=lambda v:np.asarray(v,np.float32); n=G*G
    gy,gx=np.gradient(l['elev'],CELL); mag=np.sqrt(gx**2+gy**2); d=np.arctan2(gy,gx+1e-6)
    fu=[f([getattr(FU[i],k) for i in l['fuel'].ravel()]) for k in('w_0','delta','M_x','sigma')]
    c=[np.full(n,v,np.float32) for v in(8000,.0555,.01,32,l['M'])]
    pl=[np.full(n,ws*88,np.float32),np.full(n,wd,np.float32),f(mag.ravel()),f(d.ravel())]
    return np.stack([ros(f(xs-a),f(ys-b),f(xs),f(ys),*fu,*c,*pl).reshape(G,G) for a,b in zip(DX,DY)])
@njit(cache=True)
def burn(sp,mask,ix,iy,steps,cell):   # sp already in ft per step; lines fully stop; max speed wins; cells burn until end
    H,W=mask.shape; heat=np.zeros((H,W)); on=np.zeros((H,W),np.uint8); 
    qx=np.empty(H*W,np.int32);qy=np.empty(H*W,np.int32);qx[0]=ix;qy[0]=iy;on[iy,ix]=1;h=0;t=1
    r=np.zeros((H,W))
    for s in range(steps):
        t0=t; tx=[(0,0)]; tx.clear()
        for i in range(h,t0):
            alive=False
            for k in range(8):
                x=qx[i]+DX[k];y=qy[i]+DY[k]
                if 0<=x<W and 0<=y<H and on[y,x]==0 and not mask[y,x]:
                    v=sp[k,y,x]/(1.0 if k%2==0 else 1.41421356)
                    if v>0: alive=True
                    if r[y,x]==0 and v>0: tx.append((y,x))
                    if v>r[y,x]: r[y,x]=v
        if len(tx)==0: break
        for (y,x) in tx:
            heat[y,x]+=r[y,x]; r[y,x]=0
            if heat[y,x]>cell: on[y,x]=1; qx[t]=x;qy[t]=y;t+=1
        while h<t:   # drop front cells with no unburnt neighbours
            done=True
            for k in range(8):
                x=qx[h]+DX[k];y=qy[h]+DY[k]
                if 0<=x<W and 0<=y<H and on[y,x]==0 and not mask[y,x]: done=False;break
            if done: h+=1
            else: break
    return on
def scen(l,rng,n):
    out=[]
    for _ in range(n):
        out.append((table(l,max(1,l['ws']+rng.normal(0,2)),l['wd']+rng.normal(0,25))*DT,int(rng.integers(3,G-3)),int(rng.integers(3,G-3))))
    return out
def draw(p):   # p (K,3): x,y,d(0 H,1 V)
    m=np.zeros((G,G),bool)
    for x,y,d in p.astype(int):
        if d==0: m[np.clip(y,0,G-1),max(0,x):min(G,x+L)]=1
        else: m[max(0,y):min(G,y+L),np.clip(x,0,G-1)]=1
    return m
def cost(m,sc):
    s=0
    for t,x,y in sc:
        mm=m
        if m[y,x]: mm=m.copy(); mm[y,x]=False
        s+=burn(t,mm,x,y,int(MIN/DT),CELL).sum()
    return s/len(sc)
def cem(sc,rng,pop,elite,it):
    mu=rng.uniform(5,45,(K,2)); sd=np.full((K,2),16.); pr=np.full(K,.5); best=(1e9,None)
    for _ in range(it):
        xy=np.clip(np.round(mu+sd*rng.normal(size=(pop,K,2))),0,G-1); d=(rng.random((pop,K))<pr)*1.
        c=np.concatenate([xy,d[...,None]],-1); s=np.array([cost(draw(q),sc) for q in c]); o=np.argsort(s)[:elite]
        if s[o[0]]<best[0]: best=(s[o[0]],c[o[0]])
        mu=.7*xy[o].mean(0)+.3*mu; sd=np.maximum(.7*xy[o].std(0)+.3*sd,1.); pr=np.clip(.7*d[o].mean(0)+.3*pr,.05,.95)
    return best
def heur(l):
    h={}
    c=lambda pts:np.array(pts,float)
    h['centre cross']=c([(2+15*i,32,0) for i in range(4)]+[(32,2+15*i,1) for i in range(4)])
    horiz=abs(np.cos(np.radians(l['wd'])))>.707   # wind blows vertically -> horizontal lines
    if horiz: h['2 lines across wind']=c([(2+15*i,y,0) for y in(21,42) for i in range(4)])
    else: h['2 lines across wind']=c([(x,2+15*i,1) for x in(21,42) for i in range(4)])
    return h
def job(seed):
    l=land(seed); r=np.random.default_rng(seed+10**6); plan=scen(l,r,32); test=scen(l,r,200); o={}
    z=np.zeros((G,G),bool); o['none']=cost(z,test)
    o['random']=np.mean([cost(draw(np.stack([r.integers(0,G-L,K),r.integers(0,G-L,K),r.integers(0,2,K)],1)),test) for _ in range(5)])
    for k,p in heur(l).items(): o[k]=cost(draw(p),test)
    t=time.time(); b=cem(plan,r,60,8,6); o['t_small']=time.time()-t; o['cem 360x32']=cost(draw(b[1]),test); o['plan-set 360']=b[0]
    t=time.time(); b=cem(plan,r,150,15,12); o['t_big']=time.time()-t; o['cem 1800x32']=cost(draw(b[1]),test); o['plan-set 1800']=b[0]
    return o
if __name__=='__main__':
    from multiprocessing import get_context
    l=land(0); t=table(l,l['ws'],l['wd']); print('ft/min pct',np.percentile(t,[5,25,50,75,95,99]).round(1),'cap',CELL/DT)
    burn(t,np.zeros((G,G),bool),30,30,240,CELL); a=time.time(); [cost(np.zeros((G,G),bool),scen(l,np.random.default_rng(i),1)) for i in range(20)]; print('table+fire ms',(time.time()-a)*50)
    a=time.time(); [burn(t*DT,np.zeros((G,G),bool),30,30,240,CELL) for _ in range(50)]; print('fire ms',(time.time()-a)*20)
    if len(sys.argv)>1:
        with get_context('spawn').Pool(4) as p: R=p.map(job,range(int(sys.argv[1])))
        n=np.array([r['none'] for r in R]); print('no-break burned median',np.median(n),n.min(),n.max())
        for k in R[0]:
            x=np.array([r[k] for r in R]); print('%-22s'%k, ('%.1f s'%np.median(x)) if k[:2]=='t_' else '%.1f%% (sd %.1f)'%((100*(1-x/n)).mean(),(100*(1-x/n)).std()))
