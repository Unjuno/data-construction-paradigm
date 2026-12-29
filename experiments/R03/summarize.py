import csv,numpy as np
from collections import defaultdict
search=defaultdict(list)
for r in list(csv.reader(open('search.csv')))[1:]:
    search[tuple(r[:2])].append(np.mean(list(map(float,r[7:]))))
assert all(len(v)==64 for v in search.values())
w={k:str(np.argmin(v)) for k,v in search.items()}
test=defaultdict(list)
for a,b,i,s,t,e,*_ in list(csv.reader(open('test.csv')))[1:]:
    test[(a,b),i,t].append(float(e))
for k,i in w.items():
    choices=list(dict.fromkeys(['raw','manual',*w.values()]))
    for t in ['150','600']:
        x=np.array([test[k,c,t] for c in choices])
        assert x.shape==(len(choices),10)
        m=np.median(x,1)
        y=x[choices.index(i)]
        print(*k,i,t,dict(zip(choices,m.round(6).tolist())), 'gain',round(np.median(100*(1-y/x[0])),2),'wins manual',sum(y<x[1]),'range',y.min(),y.max())
    print('seed winners',np.argmin(np.array([list(map(float,r[7:])) for r in list(csv.reader(open('search.csv')))[1:] if tuple(r[:2])==k]),axis=0))
for k,v in search.items():
    for j,u in search.items():
        if k<j and (k[0]==j[0] or k[1]==j[1]):
            print(k,j,round(np.corrcoef(np.argsort(np.argsort(v)),np.argsort(np.argsort(u)))[0,1],3))
