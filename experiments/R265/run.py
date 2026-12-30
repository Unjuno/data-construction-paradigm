import csv
import sys
from pathlib import Path
from itertools import permutations
from time import perf_counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R262.run import design,np,graph


from R264.run import simulate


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
    for seed in range(27000,28024):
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

        prefix = np.zeros((len(eq)+1,len(i),2),int)
        prefix[1:] = eq.cumsum(0)

        def loss(lo,hi,u):
            have = mask | u[:,None]
            visible = have[i]&have[j]
            err = (prefix[hi]-prefix[lo])/(hi-lo)-expected[:,:,None]
            return (hi-lo)*((err**2)*visible).sum((1,2))

        def decode(code):
            return np.array(list(code[1:]),int).astype(bool)

        gen = perf_counter()-start
        for budget in (1024,2048,4096):
            start = perf_counter()
            n = budget//24
            prior = loss(0,n,np.zeros(6,bool))
            u = decode(plans[name,keys[prior.argmin()]])
            base = decode(fixed[name])
            hits,costs = [],[]
            for arm,z in enumerate((u,rng.permutation(u),base,np.ones(6,bool))):
                first = n if arm<2 else 0
                extra = (budget-6*first)//(6+z.sum())
                cost = 6*first+extra*(6+z.sum())
                assert 0<=budget-cost<6+z.sum() and first+extra<=len(eq)
                scores = loss(first,first+extra,z)
                if first:
                    scores += prior
                hits.append(int(scores.argmin()==true))
                costs.append(cost)
            yield [seed,budget,*hits,*costs,gen,perf_counter()-start]
    print(audit/denom)
    np.testing.assert_allclose(audit/denom,[.5,.65625,.75],atol=.003,rtol=0)


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed budget selected random fixed dual sel_bits rand_bits fixed_bits dual_bits gen_s decision_s'.split())
        out.writerows(trial())
