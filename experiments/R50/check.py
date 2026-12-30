from run import numerator
from itertools import product
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R49.run import oracle

L = 4
for k in range(-4,5):
    weights = [(4*L-k)**2,2*(4*L+k)*(4*L-k),(4*L+k)**2]
    counts = [[0,0],[0,0]]
    for path in product(range(3),repeat=8):
        w = 1
        pos = 0
        maxima = [0,0]
        for j in path:
            w *= weights[j]
            for flag in (0,1):
                first = 1 if j==2 or (j==1 and flag) else -1
                second = 1 if j==2 or (j==1 and not flag) else -1
                assert first+second==2*j-2
                maxima[flag] = max(maxima[flag],pos+first,pos+first+second)
            pos += 2*j-2
        for flag in (0,1):
            for i,h in enumerate((3,4)):
                if maxima[flag]>=h:
                    counts[flag][i] += w
    for flag in (0,1):
        for i,h in enumerate((3,4)):
            assert counts[flag][i]==numerator(L,k,h,flag)
    assert counts[0][1]==oracle(4,k)[0]
