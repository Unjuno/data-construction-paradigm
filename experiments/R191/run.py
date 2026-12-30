import sys
import csv
from pathlib import Path
from time import perf_counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R190.run import np,targets,dataset,ridge,features,SPACINGS

ARMS = ('true','random','duplicate','four')


def designs(data,i,seed,split):
    z,base,_ = data
    codes = np.column_stack((z[2*i,:,:2],z[1,:,2],z[3,:,3]))
    pooled = features(codes,base,4)
    rng = np.random.default_rng([191,seed,split])
    for c in (codes,rng.permuted(codes,axis=1)):
        a,b = [features(v,base,2) for v in np.split(c,2,axis=1)]
        np.testing.assert_allclose((a+b)/2,pooled)
        yield np.column_stack([a,b[:,3:]])
    for x in (pooled,features(z[2*i],base,4)):
        yield np.column_stack([x,x[:,3:]])


def trial():
    start = perf_counter()
    tables = {p:targets(p) for p in (.45,.75)}
    ref = perf_counter()-start
    for seed in range(19100,19132):
        start = perf_counter()
        src = dataset(seed)
        weights = [ridge(x,src[2]) for x in designs(src,2,seed,0)]
        setup = perf_counter()-start
        start = perf_counter()
        data = dataset(seed,tables)
        for i,d in enumerate(SPACINGS):
            losses = [np.mean((np.clip(x@w,0,1)-data[2])**2)
                      for x,w in zip(designs(data,i,seed,1),weights)]
            yield [seed,d,*losses,setup,perf_counter()-start,ref]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow(['seed','spacing',*ARMS,'setup_s','cumulative_s','ref_s'])
        out.writerows(trial())
