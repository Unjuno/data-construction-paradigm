import csv
import sys
from pathlib import Path
from functools import lru_cache
from fractions import Fraction as F
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R385.run import scan, np, TRUE, DEN, BLOCK, freeze, average


def evaluate(policy,train,val,hits,aug,values):
    full = int((TRUE@values).max(1).sum())
    target = val@hits
    fits = [(train@m,(train+val)@m) for m in (hits,aug)]

    @lru_cache(None)
    def block(m,j):
        ix = [i for i in range(7) if m>>i&1]
        first,refit = [a[ix].sum(0) for a in fits[j]]
        winners = first==first.max()
        score = F(int(target[ix].sum(0)[winners].sum()),int(winners.sum()))
        best = refit==refit.max()
        value = F(int((BLOCK[m]@values[:,best]).sum()),int(best.sum()))
        return score,value

    @lru_cache(None)
    def result(code):
        valid = [sum(block(m,j)[0] for m in code) for j in (0,1)]
        choice = int(valid[1]>valid[0])
        risks = [(full-sum(block(m,j)[1] for m in code))/(16*DEN) for j in (0,1)]
        assert min(risks)>=0
        return *risks,risks[choice],F(choice),F(valid[0]==valid[1])

    return [average(policy,lambda c:result(c)[j]) for j in range(5)]


def trial():
    laws = {h:scan(h) for h in (0,1,2,4,8)}
    for seed in range(386000,386256):
        src = np.random.default_rng(seed).multinomial(8192,TRUE.ravel()/36864)
        policy = freeze(src.reshape(7,2))[2]
        for h,(prob,hits,aug,values) in laws.items():
            rng = np.random.default_rng([386,seed,h])
            train,val = [rng.multinomial(n,prob.ravel()).reshape(prob.shape) for n in (384,128)]
            yield [seed,h,*evaluate(policy,train,val,hits,aug,values),
                   F(int((TRUE@values).max(1).sum()),16*DEN)]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed h raw averaged chosen use_aug tie oracle'.split())
        out.writerows(trial())
