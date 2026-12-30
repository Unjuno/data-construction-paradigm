import csv
import sys
from functools import lru_cache
from pathlib import Path
from itertools import product
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R262.run import design,np


def partition(ids,keys):
    groups = {}
    for g in ids:
        groups.setdefault(keys[g],[]).append(g)
    return [tuple(v) for v in groups.values()]


def trial():
    sig,_,(i,j) = design()
    choices = np.array(sorted(product(range(2),repeat=6),key=sum))
    for s in choices:
        visible = (s[i]==s[j]) | choices[:,i] | choices[:,j]
        keys = (visible*3**np.arange(15))@sig.T
        fixed = next(sum(u) for u,k in zip(choices,keys) if len(set(k))==90)

        @lru_cache(None)
        def depth(ids):
            if len(ids)==1:
                return 0
            options = []
            for k in keys[1:7]:
                parts = partition(ids,k)
                if len(parts)>1:
                    options.append(1+max(depth(sub) for sub in parts))
            return min(options)

        for ids in partition(range(90),keys[0]):
            u = next(u for u,k in zip(choices,keys) if len(set(k[list(ids)]))==len(ids))
            cost = sum(u)
            seq = depth(ids)
            assert seq<=cost<=fixed
            chosen = keys[(choices==u).all(1)][0]
            for g in ids:
                assert sum(chosen[h]==chosen[g] for h in ids)==1
                yield ['s'+''.join(map(str,s)),g,keys[0,g],len(ids),fixed,
                       'u'+''.join(map(str,u)),cost,seq]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('sensor graph signature size fixed plan conditional sequential'.split())
        out.writerows(trial())
