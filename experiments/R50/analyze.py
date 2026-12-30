import sys
import csv
from statistics import mean

with open(sys.argv[1]) as f:
    rows = list(csv.DictReader(f))
assert len(rows)==90
for L in (4,8,16,32,64):
    g = [r for r in rows if int(r['L'])==L]
    assert all(float(r['gap'])==0 for r in g if int(r['barrier'])==L)
    odd = [r for r in g if int(r['barrier'])==L-1]
    print(L,mean(float(r['gap']) for r in odd),mean(float(r['floor']) for r in odd))
