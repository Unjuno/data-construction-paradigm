from run import csv,sys,F
with open(sys.argv[1]) as f:
    rows = list(csv.DictReader(f))
lo,hi = (F(rows[-1][k]) for k in ('lo','hi'))
print(lo,hi,float(lo),float(hi))
for r in rows:
    if F(r['mid']) in (lo,hi):
        print(float(F(r['gap'])))
