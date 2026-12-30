import csv
import sys
from fractions import Fraction

with open(sys.argv[1]) as f:
    for row in csv.DictReader(f):
        r = {k:int(v) for k,v in row.items()}
        a,b = [Fraction(r[k],r['denominator']) for k in ('full','hist')]
        assert a>=b and (not r['common'] or a==b)
        print(r['threshold'],r['common'],a,b,a-b,float(a-b))
