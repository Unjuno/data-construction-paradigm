import csv
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R413.run import np, DecisionTreeRegressor, PAIRS, policy, scan, geometry, dependence, score


def frozen():
    rows = np.loadtxt(Path(__file__).resolve().parents[1]/'R413/transfer.csv',delimiter=',',skiprows=1)
    source = rows[rows[:,0]<6]
    for size in (1,2):
        tree = DecisionTreeRegressor(max_depth=2,min_samples_leaf=32,random_state=413)
        tree.fit(source[:,4:4+size],source[:,6]-source[:,7])
        assert np.array_equal(tree.predict(rows[:,4:4+size])>0,rows[:,7+size])
        yield tree


def trial():
    budget,tree = frozen()
    n = 2048
    assert budget.predict([[np.log(n)]])[0]<0
    p,hits,_,values = scan(0)
    for i in range(6,12):
        q,hn,fp = geometry(PAIRS[i])
        for r in range(128):
            seed = 414000+200*i+r
            code = policy(np.random.default_rng(seed))
            def sample(j,law):
                rng = np.random.default_rng([414,seed,j])
                return rng.multinomial(n,law.ravel()).reshape(law.shape)
            w,c = sample(1,p),sample(2,q)
            tv = dependence(c,PAIRS[i])
            share = int(tree.predict([[np.log(n),tv]])[0]>0)
            results = [score(code,w,c,hits,hn,values,fp,k) for k in (0,1)]
            yield [i,r,seed,tv,share,*results[0][:3],*results[1][:3]]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('pair rep seed tv share miss0 fp0 mae0 miss1 fp1 mae1'.split())
        out.writerows(trial())
