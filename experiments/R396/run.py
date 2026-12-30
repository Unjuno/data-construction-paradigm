import sys
import csv
from pathlib import Path
from fractions import Fraction as F
from functools import lru_cache
root = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root))
from R395.run import np,scan,TRUE,freeze,average,BLOCK,DEN,shrink,choose


def trial():
    with open(root/'R395/shrink.csv') as f:
        old = iter(list(csv.DictReader(f)))
    laws = {h:scan(h) for h in (0,1,2,4,8)}
    _,hits,aug,_ = laws[0]
    d = 16*hits-aug
    q = (d*d).sum(1).astype(np.int64)
    for seed in range(395000,395256):
        policy = freeze(np.random.default_rng(seed).multinomial(8192,TRUE.ravel()/36864).reshape(7,2))[2]
        for h,(prob,hits,aug,values) in laws.items():
            row = next(old)
            assert (seed,h)==(int(row['seed']),int(row['h']))
            counts = np.random.default_rng([395,seed,h]).multinomial(512,prob.ravel()).reshape(prob.shape)
            raw,full = [(counts@m).astype(np.int64) for m in (hits,aug)]
            oracle = int((TRUE@values).max(1).sum())
            @lru_cache(None)
            def block(m):
                ix = [i for i in range(7) if m>>i&1]
                r,f = raw[ix].sum(0),full[ix].sum(0)
                sample = counts[ix].sum(0)
                n = int(sample.sum())
                delta = 16*r-f
                a = shrink(n,int(sample@q),int(delta@delta))
                if seed%32==0 and n>1 and delta.any():
                    z = np.repeat(d,sample,axis=0)
                    assert abs(float(a)-max(0,1-z.var(0,ddof=1).sum()/n/(z.mean(0)**2).sum()))<1e-10
                true = BLOCK[m]@values
                mass = BLOCK[m].sum()/36864
                target = true/(16*DEN*mass)
                result = []
                for strength in (F(1,4),a):
                    win = choose(r,f,strength)
                    pred = (f+float(strength)*delta)/(16*max(n,1))
                    result.extend([mass*((pred-target)**2).mean(),F(int(true[win].sum()),int(win.sum()))])
                return result
            result = [average(policy,lambda c:sum(block(m)[j] for m in c)) for j in range(4)]
            assert [(oracle-result[j])/(16*DEN) for j in (1,3)]==[F(row[k]) for k in ('fixed','adaptive')]
            yield [seed,h,result[0],result[2],row['fixed'],row['adaptive']]
    assert next(old,None) is None


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed h fixed adaptive regretF regretA'.split())
        out.writerows(trial())
