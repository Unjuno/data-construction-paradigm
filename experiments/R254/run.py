import csv
import sys
from fractions import Fraction as F
from collections import defaultdict
from pathlib import Path
from math import lcm


def read():
    with open(Path(__file__).resolve().parents[1]/'R253/pairs.csv') as f:
        return [(r['path'],F(r['sharedA']),F(r['sharedB'])) for r in csv.DictReader(f)]


def aggregate(rows,kind):
    bins = defaultdict(lambda:[F(0),F(0)])
    for z,a,b in rows:
        changes = sum(z[i]!=z[i+1] for i in (0,1,3,4))
        assert (b-a)*(-1)**changes>0
        key = dict(full=b/a,parity=changes%2,count=changes,
                   returns=(z[0]==z[2] and z[3]==z[5]))[kind]
        bins[key][0] += a
        bins[key][1] += b
    assert list(map(sum,zip(*bins.values())))==[1,1]
    return bins


if __name__=='__main__':
    rows = read()
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('kind bin A B'.split())
        for kind in ('full','parity','count','returns'):
            for key,(a,b) in aggregate(rows,kind).items():
                out.writerow([kind,key,a,b])
