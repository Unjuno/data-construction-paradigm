import csv
import sys
from pathlib import Path
from time import perf_counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R434.run import ARMS,estimate,sample,decode,split,target,np,nonreturn


def labels(batch,r,p):
    rng = np.random.default_rng([43503,batch])
    trigger,change,jump = rng.random((3,256,16,8))
    active = (trigger<.25)&(change<r[:,None,None])
    state = (active*(1+(jump<p[:,None,None]))).sum(2)%4
    return (state==0).astype(float)


def trial():
    training = testing = 0
    for rep in range(64):
        start = perf_counter()
        scores = np.zeros((3,len(ARMS)))
        residual = 0
        for batch in (2*rep,2*rep+1):
            data = sample(43501,batch)
            paths = labels(batch,*data[:2])
            params = np.vstack([split(*data[:2])]+[estimate(data,arm) for arm in ARMS])
            probs = 1-nonreturn(params,.25).reshape(-1,256)
            residual += (paths.mean(1)-probs[0]).mean()/2
            for j,y in enumerate((paths[:,0],paths.mean(1),probs[0])):
                scores[j] += ((probs[1:]-y)**2).mean(1)/2
        ids = scores.argmin(1)
        winners = [ARMS[i] for i in ids]+[(16,0)]
        training += perf_counter()-start
        start = perf_counter()
        losses = np.zeros(4)
        for batch in (2*rep,2*rep+1):
            data = sample(43502,batch)
            r,p = data[:2]
            y = decode([split(r,p)]+[estimate(data,arm) for arm in winners])
            assert abs(y[0,0]-target(r[0],p[0]))<1e-12
            losses += abs(y[:,1:]-y[:,:1]).mean(0)/2
        testing += perf_counter()-start
        yield rep,*ids,*losses,residual
    print(training,testing)


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('rep s1 s16 sexact one sixteen exact pure residual'.split())
        out.writerows(trial())
