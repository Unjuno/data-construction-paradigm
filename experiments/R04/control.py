import run as r
import numpy as np
import csv
P,Q,target,Y,_=r.simulate(*r.worlds['drag'])
X=dict(r.encode(P,Q))['round1.0']
print('nonzero fraction before scaling',np.mean(np.round((P-Q)/.06)!=0))
X[:,1]=0
r.data={('drag','zero'):(X,Y,target)}
with open('control.csv','w') as f:
    writer=csv.writer(f)
    writer.writerow('world model key seed step error'.split())
    for k in r.kinds:
        rows=sum([r.train(('drag',k,'zero',s,True)) for s in range(100,105)],[])
        writer.writerows(rows)
        for t in [150,600]:
            z=np.array([row[-1] for row in rows if row[-2]==t])
            q=sorted((int(i['seed']),float(i['error'])) for i in csv.DictReader(open('test.csv')) if i['world']=='drag' and i['key']=='round1.0' and i['model']==k and int(i['step'])==t)
            g=100*(1-np.array(q)[:,1]/z)
            print(k,t,np.median(z),np.median(g),g.min(),g.max())
