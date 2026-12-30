import sys
import csv
from pathlib import Path
from time import perf_counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R192.run import np,targets,dataset,designs,ridge,SPACINGS


def fits(seed):
    start = perf_counter()
    gram = np.zeros((63,63))
    rhs = np.zeros(63)
    offset = 193000+3*(seed-19300)
    for n,s in enumerate([seed,*range(offset,offset+3)],1):
        data = dataset(s)
        x = next(designs(data,2,s,0))
        gram += x.T@x
        rhs += x.T@data[2]
        if n in (1,4):
            w = np.linalg.solve(gram+.01*n*np.eye(63),rhs)
            if n==1:
                np.testing.assert_allclose(w,ridge(x,data[2]),atol=1e-10)
            yield n,w,perf_counter()-start


def trial():
    start = perf_counter()
    tables = {p:targets(p) for p in (.45,.75)}
    ref = perf_counter()-start
    for seed in range(19300,19332):
        heads = list(fits(seed))
        start = perf_counter()
        data = dataset(seed,tables)
        y = data[2]
        for i,d in enumerate(SPACINGS):
            x = next(designs(data,i,seed,1))
            base,l,r = np.split(x,[3,33],axis=1)
            swap = np.column_stack([base,r,l])
            for n,w,cost in heads:
                a,b = x@w,swap@w
                s,h = (a+b)/2,(a-b)/2
                energy = np.mean(h*h)
                cross = 2*np.mean(h*(s-y))
                np.testing.assert_allclose(np.mean((a-y)**2-(s-y)**2),energy+cross,atol=1e-12)
                loss = [np.mean((np.clip(z,0,1)-y)**2) for z in (a,s)]
                yield [seed,d,n,*loss,energy,cross,cost,perf_counter()-start,ref]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed spacing n original pre energy cross setup_s cumulative_s ref_s'.split())
        out.writerows(trial())
