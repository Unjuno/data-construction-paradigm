import sys
import csv
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R409.run import np,policy,scan,narrow,TRUE,BLOCK,DEN,endpoint

BUDGETS = (256,2048)


def prefixes(rng,p,sizes):
    c = np.zeros_like(p,dtype=int)
    for n in sorted(sizes):
        c += rng.multinomial(n-c.sum(),p.ravel()).reshape(p.shape)
        assert c.sum()==n
        yield n,c.copy()


def score(code,w,n,hits,hn,values,fp,pool):
    wide,negative = w@hits,n@hn
    miss = false = 0
    absent = 0
    for m in code:
        ix = [i for i in range(7) if m>>i&1]
        a,b = wide[ix].sum(0),negative.sum(0) if pool else negative[ix].sum(0)
        u,v = int(w[ix].sum()),int(n.sum()) if pool else int(n[ix].sum())
        s = a*max(1,v)-b*max(1,u)
        assert np.allclose(s/(max(1,u)*max(1,v)),a/max(1,u)-b/max(1,v))
        winners = s==s.max()
        mass = BLOCK[m].sum()/36864
        absent += mass*(not u or not v)
        miss += mass-(BLOCK[m]@values[:,winners]).mean()/(16*DEN)
        false += (BLOCK[m]@fp[:,winners]).mean()/36864
    return miss,false,(miss+false)*(endpoint(2,32)-endpoint(4,32))/2,absent


def geometry(offsets):
    from itertools import combinations
    layouts = list(combinations(range(16),4))
    pn,_ = narrow()
    tables = []
    for d in offsets:
        table = np.zeros((17,len(layouts)),int)
        for start in range(16):
            table[start] = [start in z and (start+d)%16 in z for z in layouts]
        assert np.all(table[:16].sum(1)==91)
        tables.append(table)
    fp = np.stack([pn@table for table in tables])
    q = np.hstack([TRUE[:,i:i+1]*pn/36864 for i in range(2)])
    hn = np.vstack(tables)
    assert np.allclose(q@hn,TRUE@fp/36864)
    assert np.allclose(fp.mean(1),225/256*12/240)
    return q,hn,fp


def trial():
    p,hits,_,values = scan(0)
    q,hn,fp = geometry((4,5))
    for seed in range(412000,412256):
        code = policy(np.random.default_rng(seed))
        wide = dict(prefixes(np.random.default_rng([412,seed,1]),p,BUDGETS))
        neg = dict(prefixes(np.random.default_rng([412,seed,2]),q,BUDGETS))
        for n in BUDGETS:
            for pool in (0,1):
                yield [seed,n,pool,*score(code,wide[n],neg[n],hits,hn,values,fp,pool)]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed narrow pool miss false mae absent'.split())
        out.writerows(trial())
