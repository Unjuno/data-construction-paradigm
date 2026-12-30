import sys
import csv
from pathlib import Path
from time import perf_counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R191.run import np,targets,dataset,ridge,designs,SPACINGS


def trial():
    start = perf_counter()
    tables = {p:targets(p) for p in (.45,.75)}
    ref = perf_counter()-start
    for seed in range(19200,19232):
        start = perf_counter()
        src = dataset(seed)
        w = ridge(next(designs(src,2,seed,0)),src[2])
        setup = perf_counter()-start
        start = perf_counter()
        data = dataset(seed,tables)
        y = data[2]
        for i,d in enumerate(SPACINGS):
            x = next(designs(data,i,seed,1))
            base,l,r = np.split(x,[3,33],axis=1)
            a = x@w
            b = np.column_stack([base,r,l])@w
            s,h = (a+b)/2,(a-b)/2
            pooled = (l+r)/2
            np.testing.assert_allclose(s,np.column_stack([base,pooled,pooled])@w,atol=1e-12)
            energy = np.mean(h*h)
            cross = 2*np.mean(h*(s-y))
            np.testing.assert_allclose(np.mean((a-y)**2-(s-y)**2),energy+cross,atol=1e-12)
            u,v = np.clip(a,0,1),np.clip(b,0,1)
            loss = [np.mean((z-y)**2) for z in (u,v,np.clip(s,0,1),(u+v)/2)]
            yield [seed,d,*loss,energy,cross,setup,perf_counter()-start,ref]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed spacing original swapped pre post energy cross setup_s cumulative_s ref_s'.split())
        out.writerows(trial())
