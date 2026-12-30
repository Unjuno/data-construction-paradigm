from run import csv,sys,F
from itertools import groupby
with open(sys.argv[1]) as f:
    for r,g in groupby(csv.DictReader(f),lambda x:x['rate']):
        rows = list(g)
        s,l,v,o = [sum(F(row[k]) for row in rows) for k in ('short','long','frozen','optimum')]
        assert s==l
        base = F(rows[0]['fixed'])
        print(r,[row['route'] for row in rows],float(v),float(o),float(v-base),float(o-s))
        if r=='1/4':
            print('residual',F(rows[0]['source_ref'])-o)
