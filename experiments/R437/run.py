import csv
import sys
from pathlib import Path
from time import perf_counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R434.run import ARMS,estimate,sample,decode,split,target,np,nonreturn


def labels(batch,r,p):
    rng = np.random.default_rng([43703,batch])
    trigger,change,jump = rng.random((3,256,16,8))
    active = (trigger<.25)&(change<r[:,None,None])
    state = (active*(1+(jump<p[:,None,None]))).sum(2)%4
    return (state==0).astype(float)


def trial():
    training = testing = 0
    for rep in range(256):
        start = perf_counter()
        scores = np.zeros((3,len(ARMS)))
        allocations = [(1360,1),(1020,4),(510,16)]
        for n,m in allocations:
            assert n*(64+8*m)==97920
        for part in range(6):
            batch = 6*rep+part
            data = sample(43701,batch)
            paths = labels(batch,*data[:2])
            params = np.vstack([estimate(data,arm) for arm in ARMS])
            probs = 1-nonreturn(params,.25).reshape(-1,256)
            for j,(n,m) in enumerate(allocations):
                take = min(256,max(0,n-256*part))
                y = paths[:take,:m].mean(1)
                scores[j] += ((probs[:,:take]-y)**2).sum(1)/n
        ids = scores.argmin(1)
        winners = [ARMS[i] for i in ids]+[(16,0)]
        training += perf_counter()-start
        start = perf_counter()
        losses = np.zeros(4)
        for batch in (2*rep,2*rep+1):
            data = sample(43702,batch)
            r,p = data[:2]
            y = decode([split(r,p)]+[estimate(data,arm) for arm in winners])
            assert abs(y[0,0]-target(r[0],p[0]))<1e-12
            losses += abs(y[:,1:]-y[:,:1]).mean(0)/2
        testing += perf_counter()-start
        yield rep,*ids,*losses
    print(training,testing)


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('rep s1 s4 s16 one four sixteen pure'.split())
        out.writerows(trial())
