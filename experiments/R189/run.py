import sys
import csv
from pathlib import Path
from time import perf_counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R188.run import np,targets,dataset,fit,risks,routes,features,SPACINGS


def trial():
    start = perf_counter()
    tables = {p:targets(p) for p in (.45,.75)}
    ref = perf_counter()-start
    for seed in range(18900,18932):
        start = perf_counter()
        source = dataset(seed)
        two,four = [fit(source,n) for n in (2,4)]
        setup = perf_counter()-start
        start = perf_counter()
        data = dataset(seed,tables)
        for i,d in enumerate(SPACINGS):
            codes,base,_ = data
            first = features(codes[2*i],base)
            last = features(codes[2*i,:,2:],base)
            np.testing.assert_allclose((first+last)/2,features(codes[2*i],base,4))
            choice = next(routes(codes,i))
            a,b,c,e = [risks(data,w,i,n) for w in (two,four) for n in (2,4)]
            yield [seed,d,a[np.arange(32),choice].mean(),a[:,2].mean(),b[:,2].mean(),
                   c[:,2].mean(),e[:,2].mean(),a[:,i].mean(),e[:,i].mean(),a.mean(),e.mean(),
                   setup,perf_counter()-start,ref]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed spacing learned f22 f24 f42 f44 informed2 informed4 uniform2 uniform4 setup_s cumulative_s ref_s'.split())
        out.writerows(trial())
