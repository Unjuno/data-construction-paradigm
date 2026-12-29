import numpy as np,csv
from collections import defaultdict,Counter
groups=defaultdict(lambda:defaultdict(dict))
for r in csv.DictReader(open('scores.csv')):
    groups[r['world'],r['model'],r['seed']][int(r['step'])][r['key']]=r
assert len(groups)==72
stats=defaultdict(list)
with open('paths.csv','w') as out:
    wr=csv.writer(out)
    wr.writerow('world model seed step dynamic fixed early dynamic_error fixed_error early_error'.split())
    for (w,m,s),ts in sorted(groups.items()):
        assert len(ts)==12
        path=[]
        vals=[]
        for t,x in sorted(ts.items()):
            assert len(x)==14
            k,=[k for k,r in x.items() if r['selected']=='1']
            assert k==min(x,key=lambda j:float(x[j]['dynamic_val']))
            if t==50: early=k
            best=min(x,key=lambda j:float(x[j]['fixed_val']))
            vals.append([float(x[k]['dynamic_test']),float(x[best]['fixed_test']),float(x[early]['fixed_test'])])
            if w=='drag' and k=='round1.0':
                assert x[k]['dynamic_test']==x['off']['dynamic_test']
                k='off'
            path.append(k)
            wr.writerow([w,m,s,t,k,best,early,*vals[-1]])
        a=np.array(vals)
        stats[w,m].append([*(100*(1-a[2,0]/a[2,1:])),*(100*(1-a[-1,0]/a[-1,1:])),sum(i!=j for i,j in zip(path,path[1:])),*path])
allrows=[]
for pair,rows in sorted(stats.items()):
    a=np.array(rows)[:,:5].astype(float)
    allrows.extend(a)
    print(*pair,np.median(a,0).round(2),(a>0).sum(0),np.round([min(a[:,2]),max(a[:,2])],2),*[Counter(r[i] for r in rows).most_common(2) for i in (5,7,-1)])
a=np.array(allrows)
print('all',np.median(a,0),(a>0).sum(0),(a==0).sum(0),a.sum(0))
