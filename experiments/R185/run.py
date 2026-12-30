import sys
import csv
from pathlib import Path
from time import perf_counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R184.run import np,paths,read


def trial():
    for seed in range(18500,18532):
        start = perf_counter()
        data = [paths(seed,32,1850+i,p) for i,p in enumerate((.45,.75))]
        z = np.stack([[read(*r,d)[:,:2] for d in (2,3,4)] for r in data])
        for u,b in [(1,1),(2,1),(2,2)]:
            l,x,h = [z[:,j,:,:k].mean(2) for j,k in enumerate((b,u,b))]
            def cov(a,c):
                return ((a-a.mean(1,keepdims=True))*(c-c.mean(1,keepdims=True))).sum(1).mean()/4095
            def var(a):
                return a.var(1,ddof=1).mean()
            np.testing.assert_allclose(var(x-h),var(x)+var(h)-2*cov(x,h))
            means = [a.reshape(2,32,128).mean((0,2)) for a in (l,x,h)]
            left,mid,right = means
            correct = ((mid-left)*(mid-right)<=0).mean()
            yield [seed,u+2*b,var(x),var(x-h),var(x-l),cov(x,h),var(h),correct,perf_counter()-start]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed reads marginal upper lower covariance reference acc elapsed_s'.split())
        out.writerows(trial())
