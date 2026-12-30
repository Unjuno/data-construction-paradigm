import sys
import csv
from collections import Counter
from fractions import Fraction
from run import TOTAL,DEN

groups = {}
totals = {}
with open(sys.argv[1]) as f:
    for row in csv.DictReader(f):
        view = row.pop('view')
        r = {k:int(v) for k,v in row.items()}
        key = tuple(sorted(r[k] for k in 'abcd'))
        n = (r['n4'],r['n8'])
        assert r['score']==n[0]*r['reward4']+n[1]*r['reward8']
        bucket = groups.setdefault(key,Counter())
        totals.setdefault(view,Counter()).update(r)
        if view=='full':
            bucket.update(r)
        else:
            assert all(r[k]==bucket[k] for k in ('n4','n8'))
            assert r['errors']>=bucket['errors'] and r['score']<=bucket['score']
for view,r in totals.items():
    assert r['n4']==r['n8']==TOTAL//2
    error = Fraction(r['errors'],TOTAL)
    success = Fraction(r['score'],TOTAL*DEN)
    print(view,error,float(error),success,float(success))
print('witness',next(((k,r['n4'],r['n8']) for k,r in groups.items() if min(r['n4'],r['n8'])>r['errors']),None))
