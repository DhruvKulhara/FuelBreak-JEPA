import os,sys,logging; sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','fbjepa')); logging.disable(50)
import numpy as np
from multiprocessing import get_context
def job(l):
    logging.disable(50)
    from fastsim import speed_table
    from simfire_tools import rebuild
    sim,ign,nb=rebuild(l)
    wd=float(np.asarray(sim.fire_manager.U_dir)[0,0]); ws=float(np.asarray(sim.fire_manager.U)[0,0])
    return speed_table(sim).astype(np.float64),ign,nb,wd,ws,l,sim.terrain.elevations.squeeze().astype(np.float32)
if __name__=='__main__':
    for name,ids in (('val',[i*10+8 for i in range(200)]),('test',[i*10+9 for i in range(300)])):
        with get_context('spawn').Pool(4) as p: r=p.map(job,ids,chunksize=5)
        np.savez(f'{name}.npz',speed=np.stack([a[0] for a in r]),ign=np.array([a[1] for a in r]),nb=np.array([a[2] for a in r]),wd=np.array([a[3] for a in r]),ws=np.array([a[4] for a in r]),id=np.array([a[5] for a in r]),elev=np.stack([a[6] for a in r]))
        print(name,len(r))
