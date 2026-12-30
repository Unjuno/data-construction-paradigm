import csv
import sys
from pathlib import Path
root = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root))
from R375.run import cases,np,brier


def refines(new,old):
    return all(any(x&y==x for y in old) for x in new)


def trial():
    with open(root/'R375/fidelity.csv') as f:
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
                assert [int(old[j]) for j in ('a','b','eighths','held','chosen')]==[a,b,k,t+1,loss[base,t]]
                ids = np.flatnonzero(ok & (sizes<=m+1))
                free = choose(ids)
                nested = choose([i for i in ids if refines(codes[i],codes[base])])
                assert loss[nested,t]<=loss[base,t] and risk[free]<=risk[nested]<=risk[base]
                yield [a,b,k,t+1,m,sizes[free],sizes[nested],loss[base,t],loss[free,t],loss[nested,t],
                       loss[ids,t].min(),sum(risk[i]==risk[free] for i in ids),
                       *['.'.join(map(str,sorted(codes[i]))) for i in (base,free,nested)]]
        assert next(rows,None) is None


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('a b eighths held m free_size nested_size base free nested oracle ties old_code new_code nested_code'.split())
        out.writerows(trial())
