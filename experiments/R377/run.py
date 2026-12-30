import csv
import sys
from pathlib import Path
root = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root))
from R375.run import cases,np,brier


def refines(new,old):
    return all(any(x&y==x for y in old) for x in new)


def trial():
    with open(root/'R376/capacity.csv') as f:
        rows = csv.DictReader(f)
        for (a,b,k),counts,codes,sizes,loss in cases():
            risk = [brier(c,counts*[k,8-k]) for c in codes]
            def choose(ids):
                return min(ids,key=lambda i:(risk[i],sorted(codes[i])))
            for t in range(4):
                ok = np.delete(loss,t,axis=1).sum(1)==0
                m = sizes[ok].min()
                base = choose(np.flatnonzero(ok & (sizes==m)))
                old = next(rows)
                assert [int(old[j]) for j in ('a','b','eighths','held','base')]==[a,b,k,t+1,loss[base,t]]
                previous = nested = base
                for budget in range(m,len(counts)+1):
                    ids = np.flatnonzero(ok & (sizes<=budget))
                    free = choose(ids)
                    refined = choose([i for i in ids if refines(codes[i],codes[nested])])
                    assert loss[refined,t]<=loss[nested,t] and risk[free]<=risk[previous]
                    if budget==m+1:
                        assert [loss[free,t],loss[refined,t]]==[int(old['free']),int(old['nested'])]
                    if budget==len(counts):
                        assert loss[free,t]==loss[refined,t]==0
                    yield [a,b,k,t+1,m,budget,loss[free,t],loss[refined,t],loss[free,t]-loss[previous,t],
                           int(refines(codes[free],codes[previous])),sum(risk[i]==risk[free] for i in ids),
                           risk[free],(int(sizes[free])-1).bit_length(),'.'.join(map(str,sorted(codes[free])))]
                    previous,nested = free,refined
        assert next(rows,None) is None


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('a b eighths held m budget free nested increase refines ties brier bits code'.split())
        out.writerows(trial())
