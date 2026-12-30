import csv
import sys
import numpy as np
from pathlib import Path
from time import perf_counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R254.run import read


def trial():
    rows = read()
    p = np.array([[float(a),float(b)] for _,a,b in rows]).T
    bits = np.array([[z[i]!=z[i+1] for i in (0,1,3,4)] for z,_,_ in rows])
    patterns = bits@np.array([1,2,4,8])
    counts = bits.sum(1)
    target = counts%2==0
    assert np.array_equal(target,p[1]>p[0])
    for seed in range(25500,25564):
        rng = np.random.default_rng(seed)
        observed = np.zeros_like(p,dtype=int)
        prev = 0
        for n in (1024,8192,65536):
            start = perf_counter()
            observed += np.stack([rng.multinomial(n-prev,q) for q in p])
            prev = n
            gen = perf_counter()-start
            for arm,index in enumerate((np.arange(len(rows)),patterns,counts,patterns)):
                start = perf_counter()
                diff = observed[1]-observed[0]
                if arm==3:
                    pooled = observed.sum(0)
                    diff = 2*rng.multivariate_hypergeometric(pooled,n)-pooled
                assert diff.sum()==0
                table = np.bincount(index,weights=diff)>0
                fit = perf_counter()-start
                pos = table[index]
                signed = (p[1]-p[0])[pos].sum()
                recovered = np.array_equal(pos,target) or np.array_equal(pos,~target)
                yield [seed,n,arm,signed,int(recovered),gen,fit,np.packbits(table).tobytes().hex()]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed n arm signed recovered gen_s fit_s code'.split())
        out.writerows(trial())
