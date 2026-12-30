import csv
import sys
from fractions import Fraction as F
from functools import lru_cache
from itertools import combinations
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R385.run import np,scan,TRUE,freeze,average,BLOCK,DEN

layouts = [sum(1<<i for i in z) for z in combinations(range(16),4)]
orbit = np.array([min(((z<<j)|(z>>(16-j)))&65535 for j in range(16)) for z in layouts])


def score(policy,counts,hits,aug,values):
    raw,full = counts@hits,counts@aug
    oracle = int((TRUE@values).max(1).sum())
    @lru_cache(None)
    def block(m):
        idx = [i for i in range(7) if m>>i&1]
        r,f = raw[idx].sum(0),full[idx].sum(0)
        true = BLOCK[m]@values
        def mean(mask):
            return F(int(true[mask].sum()),int(mask.sum()))
        def best(z):
            return mean(z==z.max())
        win = f==f.max()
        lex = f*(int(counts.sum())+1)+r
        assert np.array_equal(lex==lex.max(),win & (r==r[win].max()))
        phase = F(0)
        for code in np.unique(orbit[win]):
            mask = orbit==code
            assert win[mask].all()
            phase += int(mask.sum())*mean(mask & (r==r[mask].max()))
        return best(r),mean(win),best(16*r+3*f),best(lex),phase/int(win.sum())
    return [average(policy,lambda c:(oracle-sum(block(m)[j] for m in c))/(16*DEN)) for j in range(5)]


def trial():
    laws = [scan(h) for h in range(3)]
    for seed in range(392000,392256):
        policy = freeze(np.random.default_rng(seed).multinomial(8192,TRUE.ravel()/36864).reshape(7,2))[2]
        for h,(prob,hits,aug,values) in enumerate(laws):
            counts = np.random.default_rng([392,seed,h]).multinomial(512,prob.ravel()).reshape(prob.shape)
            yield [seed,h,*score(policy,counts,hits,aug,values)]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed h raw full partial lex phase'.split())
        out.writerows(trial())
