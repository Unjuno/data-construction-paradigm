import sys
import csv

with open(sys.argv[1]) as f:
    rows = list(csv.DictReader(f))
a = {(int(r['reads']),int(r['threshold'])):float(r['risk']) for r in rows}
assert len(rows)==len(a)==20
def regret(b):
    best = min(range(10),key=lambda q:a[b,q])
    print(b,best,a[b,3],a[b,best],a[b,3]-a[b,best])
    return a[b,3]-a[b,best]
print('difference',regret(768)-regret(4608))
