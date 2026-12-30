from run import csv,sys,F,Counter
with open(sys.argv[1]) as f:
    rows = list(csv.DictReader(f))
for L in (4,8,12):
    n = 2**(L+1)
    for collapse in (False,True):
        a,b = Counter(),Counter()
        for row in rows:
            if int(row['L'])==L:
                k = row['pattern']
                (a if row['width']=='1' else b)[k.count('1') if collapse else k] += int(row['frequency'])
        assert sum(a.values())==sum(b.values())==n
        tv = F(sum(abs(a[k]-b[k]) for k in set(a)|set(b)),2*n)
        assert tv<=F(4*8,n)
        print(L,collapse,tv,float(tv))
