import sys
import csv
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R409.run import np,policy,scan,narrow,TRUE,BLOCK,DEN,endpoint

BUDGETS = (0,32,64,128,256,384,448)


def prefixes(rng,p,sizes):
    c = np.zeros_like(p,dtype=int)
    for n in sorted(sizes):
        c += rng.multinomial(n-c.sum(),p.ravel()).reshape(p.shape)
        assert c.sum()==n
        yield n,c.copy()


def score(code,w,n,hits,hn,values,fp):
    wide,negative = w@hits.astype(int),n@hn
    miss = false = 0
    absent = 0
    for m in code:
        ix = [i for i in range(7) if m>>i&1]
        a,b = wide[ix].sum(0),negative[ix].sum(0)
        u,v = int(w[ix].sum()),int(n[ix].sum())
        s = a*max(1,v)-b*max(1,u)
        assert np.allclose(s/(max(1,u)*max(1,v)),a/max(1,u)-b/max(1,v))
        winners = s==s.max()
        mass = BLOCK[m].sum()/36864
        absent += mass*(not u or not v)
        miss += mass-(BLOCK[m]@values[:,winners]).mean()/(16*DEN)
        false += mass*fp[winners].mean()
    return miss,false,(miss+false)*(endpoint(2,32)-endpoint(4,32))/2,absent


def trial():
    p,hits,_,values = scan(0)
    pn,hn = narrow()
    q = TRUE.sum(1)[:,None]/36864*pn
    for seed in range(410000,410256):
        code = policy(np.random.default_rng(seed))
        wide = dict(prefixes(np.random.default_rng([410,seed,1]),p,[512-n for n in BUDGETS]))
        neg = dict(prefixes(np.random.default_rng([410,seed,2]),q,BUDGETS))
        for n in BUDGETS:
            yield [seed,n,*score(code,wide[512-n],neg[n],hits,hn,values,pn@hn)]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed narrow miss false mae absent'.split())
        out.writerows(trial())
