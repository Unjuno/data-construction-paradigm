import csv
import sys
from pathlib import Path
from itertools import permutations
from time import perf_counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R262.run import design,np,graph


def simulate(rng,order):
    rate = rng.choice([0,.25,.5,.75,1],1024,p=[1/16,1/4,3/8,1/4,1/16])
    x = rng.integers(2,size=(1024,6,2))
    for k in (1,2,4,5):
        copy = rng.random(1024)<rate
        x[copy,k] = x[copy,k-1]
    return x[:,np.argsort(order)]


def trial():
    sig,_,(i,j) = design()
    expected = np.array([.5,.65625,.75])[sig]
    graphs = sorted(set(map(graph,permutations(range(6)))))
    root = Path(__file__).resolve().parents[1]
    with open(root/'R263/plans.csv') as f:
        plans = {(r['sensor'],int(r['signature'])):r['plan'] for r in csv.DictReader(f)}
    fixed = {}
    with open(root/'R262/upgrades.csv') as f:
        for r in csv.DictReader(f):
            if int(r['universal']):
                fixed.setdefault(r['sensor'],r['upgrade'])
    audit = np.zeros(3)
    denom = np.zeros(3)
    for seed in range(26400,26912):
        start = perf_counter()
        rng = np.random.default_rng(seed)
        order = rng.permutation(6)
        true = graphs.index(graph(order))
        s = rng.integers(2,size=6)
        name = 's'+''.join(map(str,s))
        x = simulate(rng,order)
        eq = x[:,i]==x[:,j]
        for d in range(3):
            audit[d] += eq[:,sig[true]==d].sum()
            denom[d] += eq[:,sig[true]==d].size
        mask = s[:,None]==np.arange(2)
        keys = sig@((s[i]==s[j])*3**np.arange(15))

        def predict(sample,u):
            have = mask | u[:,None]
            visible = have[i]&have[j]
            err = sample.mean(0)-expected[:,:,None]
            return ((err**2)*visible).sum((1,2)).argmin()

        def decode(code):
            return np.array(list(code[1:]),int).astype(bool)

        gen = perf_counter()-start
        for n in (64,512):
            start = perf_counter()
            guess = predict(eq[:n],np.zeros(6,bool))
            u = decode(plans[name,keys[guess]])
            base = decode(fixed[name])
            hits = [int(predict(eq[512:],z)==true) for z in (u,rng.permutation(u),base)]
            yield [seed,n,int(keys[guess]==keys[true]),u.sum(),base.sum(),*hits,gen,perf_counter()-start]
    print(audit/denom)
    np.testing.assert_allclose(audit/denom,[.5,.65625,.75],atol=.003,rtol=0)


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed n initial cost fixed_cost selected random fixed gen_s decision_s'.split())
        out.writerows(trial())
