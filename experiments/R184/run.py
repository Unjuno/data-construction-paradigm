import sys
import csv
from pathlib import Path
from time import perf_counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R183.run import np,paths,read,SPACINGS,SIZES

ALLOC = [([0,1],[0],[0]),([0,1],[2],[3]),([0],[0],[0]),([0,1,2,3],)*3]


def trial():
    for seed in range(18400,18432):
        for control,pair in enumerate(((.45,.75),(0.,0.))):
            start = perf_counter()
            data = [paths(seed,32,1840+i,p) for i,p in enumerate(pair)]
            block = [np.stack(u,axis=1).reshape(8192,*u[0].shape[1:]) for u in zip(*data)]
            gen = perf_counter()-start
            start = perf_counter()
            z = np.stack([read(*block,d) for d in range(1,6)]).reshape(5,32,256,4)
            for j,(u,l,h) in enumerate(ALLOC):
                for n in SIZES:
                    a,b = [z[k,:,:n][:,:,ix].mean((1,2)) for k,ix in [(1,l),(3,h)]]
                    x = z[::2,:,:n][:,:,:,u].mean((2,3))
                    pred = np.where(x>np.maximum(a,b),1,np.where(x<np.minimum(a,b),5,3))
                    acc = (pred==np.array(SPACINGS)[:,None]).mean(1)
                    yield [seed,control,j,n,*acc,acc.mean(),gen,perf_counter()-start]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed control arm n acc1 acc3 acc5 overall gen_s cumulative_s'.split())
        out.writerows(trial())
