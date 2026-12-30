import sys
import csv
from pathlib import Path
from sklearn.tree import DecisionTreeRegressor, export_text
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R412.run import np, geometry, policy, prefixes, scan, score, BUDGETS

PAIRS = [(1,1),(2,2),(3,3),(4,5),(1,4),(2,5),
         (6,6),(7,7),(8,8),(6,7),(7,8),(8,6)]


def dependence(counts, offsets):
    # Collapse indistinguishable outcomes before computing any statistic.
    observed = np.zeros((7,8))
    for d,block in zip(offsets,np.hsplit(counts,2)):
        observed[:,d-1] += block[:,:16].sum(1)
    observed /= max(1,observed.sum())
    return abs(observed-np.outer(observed.sum(1),observed.sum(0))).sum()/2


def samples(indices,reps):
    p,hits,_,values = scan(0)
    for i in indices:
        q,hn,fp = geometry(PAIRS[i])
        for r in range(reps):
            seed = 413000+100*i+r
            code = policy(np.random.default_rng(seed))
            w = dict(prefixes(np.random.default_rng([413,seed,1]),p,BUDGETS))
            for n,c in prefixes(np.random.default_rng([413,seed,2]),q,BUDGETS):
                tv = dependence(c,PAIRS[i])
                assert (tv<1e-12)==(PAIRS[i][0]==PAIRS[i][1])
                risks = [score(code,w[n],c,hits,hn,values,fp,k)[2] for k in (0,1)]
                yield [i,r,seed,n,np.log(n),tv,*risks]


def run(out):
    source = np.array(list(samples(range(6),48)))
    models = []
    for size in (1,2):
        model = DecisionTreeRegressor(max_depth=2,min_samples_leaf=32,random_state=413)
        model.fit(source[:,4:4+size],source[:,6]-source[:,7])
        print(export_text(model,decimals=7))
        models.append(model)
    for rows in (source,samples(range(6,12),96)):
        for row in rows:
            out.writerow([*row,*[int(m.predict([row[4:5+j]])[0]>0) for j,m in enumerate(models)]])


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('pair rep seed n logn tv separate shared budget tree'.split())
        run(out)
