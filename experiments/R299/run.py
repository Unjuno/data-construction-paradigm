import csv
import sys
from collections import Counter
from fractions import Fraction as F


def distribution(N,size,width):
    # Each bin is a translate of the first. Include wrap-around at b=0.
    flags = Counter()
    for start in range(size):
        mask = sum(1<<i for i in range(8) if (i-start)%N<width)
        flags[mask] += 1
    changes = Counter()
    for mask,freq in flags.items():
        observed = mask
        while True:
            changes[observed] += freq*3**observed.bit_count()*4**(4-mask.bit_count())
            if not observed:
                break
            observed = (observed-1)&mask
    assert sum(changes.values())==size*256
    return flags,changes


def trial():
    for L in (4,8,12):
        N = 2**(L+1)
        for b in range(L+2):
            size = N>>b
            laws = [distribution(N,size,w) for w in (1,4)]
            scores = []
            for a,c in zip(*laws):
                scores.append(F(sum(abs(a[k]-c[k]) for k in set(a)|set(c)),2*sum(a.values())))
            assert scores[1]<=scores[0]<=F(32,size)
            if b==0:
                assert scores[0]==F(9,N)
                control = scores.copy()
            if b==L+1:
                assert scores==[1,F(63,64)]
            yield [L,b,size,*scores,*control]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('L bits size flags changes irrelevant_flags irrelevant_changes'.split())
        out.writerows(trial())
