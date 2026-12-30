import csv
import sys
from pathlib import Path
from time import perf_counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R182.run import np,paths,read,SPACINGS
from R181.run import population

SIZES = (16,64,256)


def trial():
    mu = [population(32,(.45,.75),d)[0] for d in range(1,6)]
    assert (np.diff(mu)<0).all()
    for seed in range(18300,18332):
        for control,pair in enumerate(((.45,.75),(0.,0.))):
            start = perf_counter()
            blocks = []
            for j in range(3):
                data = [paths(seed,32,1830+2*j+i,p) for i,p in enumerate(pair)]
                blocks.append([np.stack(u,axis=1).reshape(8192,*u[0].shape[1:]) for u in zip(*data)])
            gen = perf_counter()-start
            start = perf_counter()
            def values(j,d):
                return read(*blocks[j],d).mean(1).reshape(32,256)
            obs = np.stack([values(0,d) for d in SPACINGS])
            for independent in (0,1):
                refs = np.stack([values(independent,2),values(2*independent,4)])
                for n in SIZES:
                    a,b = refs[:,:,:n].mean(2)
                    z = obs[:,:,:n].mean(2)
                    pred = np.where(z>np.maximum(a,b),1,np.where(z<np.minimum(a,b),5,3))
                    acc = (pred==np.array(SPACINGS)[:,None]).mean(1)
                    yield [seed,control,independent,n,*acc,acc.mean(),(a<=b).mean(),gen,perf_counter()-start]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed control independent n acc1 acc3 acc5 overall inverted gen_s cumulative_s'.split())
        out.writerows(trial())
