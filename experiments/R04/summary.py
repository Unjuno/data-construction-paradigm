import csv,numpy as np
from collections import defaultdict
def read(name,count):
    d=defaultdict(dict)
    for r in csv.DictReader(open(name+'.csv')):
        d[r['world'],r['model'],int(r['step']),r['key']][int(r['seed'])]=float(r['error'])
    assert sum(map(len,d.values()))==count
    return {k:np.array([v[s] for s in sorted(v)]) for k,v in d.items()}
a=read('search',351)
b=read('test',1170)
with open('summary.csv','w') as f:
    out=csv.writer(f)
    out.writerow('world model step selected linear tanh power round median_error raw_gain_pct raw_min raw_max raw_wins linear_gain_pct linear_min linear_max linear_wins'.split())
    for w,m in sorted(set(k[:2] for k in a)):
        rank=sorted([k[-1] for k in a if k[:2]==(w,m)],key=lambda x:a[w,m,150,x].mean())
        picks=[next(x for x in rank if x.startswith(family)) for family in ['','linear','tanh','power','round']]
        for t in [150,600]:
            y=b[w,m,t,picks[0]]
            row=[w,m,t,*picks,round(np.median(y),7)]
            for ref in ['raw',picks[1]]:
                g=100*(1-y/b[w,m,t,ref])
                row.extend([round(z,2) for z in [np.median(g),min(g),max(g)]]+[sum(g>0)])
            out.writerow(row)
