import csv
import sys
from collections import Counter
from fractions import Fraction as F


def trial():
    for L in (4,8,12):
        n = 2**(L+1)
        for width in (1,4):
            counts = Counter()
            for start in range(n):
                interval = {(start+j)%n for j in range(width)}
                assert F(len(interval),n)==F(width,n)
                pattern = ''.join(str(int(i in interval)) for i in range(8))
                counts[pattern] += 1
            assert counts['00000000']==n-7-width
            for j in range(8):
                assert sum(v for k,v in counts.items() if k[j]=='1')==width
            for k,v in sorted(counts.items()):
                yield [L,width,k,v]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('L width pattern frequency'.split())
        out.writerows(trial())
