import sys
import csv
from pathlib import Path
from time import perf_counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R188.run import np,targets,dataset,fit,risks,routes,features,SPACINGS,MAP

ARMS = ('shared','disjoint','four')


def design(data,i,arm):
    z,base,_ = data
    if arm=='four':
        codes = z[2*i]
    else:
        l,h = (0,0) if arm=='shared' else (2,3)
        codes = np.column_stack((z[2*i,:,:2],z[1,:,l],z[3,:,h]))
    x = features(codes,base,4)
    np.testing.assert_allclose(x[:,3:13],sum(MAP[c] for c in codes.T)/4)
    return x


def ridge(x,y):
    return np.linalg.solve(x.T@x+.01*np.eye(x.shape[1]),x.T@y)


def trial():
    start = perf_counter()
    tables = {p:targets(p) for p in (.45,.75)}
    ref = perf_counter()-start
    for seed in range(19000,19032):
        start = perf_counter()
        src = dataset(seed)
        two = fit(src)
        heads = [ridge(design(src,2,k),src[2]) for k in ARMS]
        setup = perf_counter()-start
        start = perf_counter()
        data = dataset(seed,tables)
        for i,d in enumerate(SPACINGS):
            risk = risks(data,two,i)
            route = next(routes(data[0],i))
            losses = [np.mean((np.clip(design(data,i,k)@w,0,1)-data[2])**2)
                      for k,w in zip(ARMS,heads)]
            yield [seed,d,risk[np.arange(32),route].mean(),risk[:,2].mean(),
                   *losses,setup,perf_counter()-start,ref]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed spacing learned two shared disjoint four setup_s cumulative_s ref_s'.split())
        out.writerows(trial())
