from run import csv,sys,F
with open(sys.argv[1]) as f:
    rows = list(csv.DictReader(f))
assert len(rows)==45
for k in ('fixed','group'):
    gains = [(F(x['value'])-F(x[k]),x['rate'],x['budget']) for x in rows]
    print(k,sum(v>0 for v,_,_ in gains),max(gains),float(max(gains)[0]))
    print([(r,b,round(float(v),6)) for v,r,b in gains if v>0])
print(sum(float(r['cumulative_s']) for r in rows if r['budget']=='16'))
