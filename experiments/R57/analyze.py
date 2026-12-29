import sys
import csv

with open(sys.argv[1]) as f:
    rows = list(csv.DictReader(f))
a = {(float(r['c']),r['design']):r for r in rows}
assert len(rows)==len(a)==12
for c in (0,.1,.2,.3,.4,.5):
    x,y = a[c,'shared'],a[c,'separate']
    print(c,'excess',float(x['risk'])-float(x['oracle']),'separation gain',
          float(x['risk'])-float(y['risk']),'vs no probe',float(x['risk'])-float(x['no_probe']))
