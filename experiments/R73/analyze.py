from run import sys,csv,RATIOS
from statistics import mean

with open(sys.argv[1]) as f:
    rows = list(csv.DictReader(f))
a = {(int(r['L']),int(r['ratio']),int(r['threshold'])):float(r['risk']) for r in rows}
assert len(rows)==len(a)==120
def best(L,r):
    return min(range(10),key=lambda q:a[L,r,q])
def regret(r,q):
    return a[20,r,q]-a[20,r,best(20,r)]
gains = []
for r in RATIOS:
    f,m = best(8,8),best(8,r)
    print(r,f,m,best(20,r),regret(r,f),regret(r,m))
    gains.append(regret(r,f)-regret(r,m))
print('primary',mean(gains))
