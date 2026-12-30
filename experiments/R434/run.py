import sys
import csv
from pathlib import Path
from time import perf_counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R433.run import ARMS,estimate,sample,decode,split,target,np,E,J,K


def nonreturn(params,activation):
    a,b = params.T
    mat = E+activation*(a[:,None,None]*(J-E)+b[:,None,None]*(K-E))
    v = np.tile(E[0],(len(a),1,1))
    for _ in range(8):
        v = v@mat
    prob = v[:,0,1:].sum(1)
    if activation<1e-6:
        assert np.max(abs(prob/(8*activation)-a-b))<1e-7
    return prob


def trial():
    training = testing = 0
    for rep in range(32):
        start = perf_counter()
        scores = np.zeros((2,len(ARMS)))
        for batch in (2*rep,2*rep+1):
            data = sample(43401,batch)
            params = np.vstack([split(*data[:2])]+[estimate(data,arm) for arm in ARMS])
            for j,activation in enumerate((.25,2**-31)):
                probs = nonreturn(params,activation).reshape(-1,256)
                scores[j] += abs(probs[1:]-probs[:1]).mean(1)/2
        winners = [ARMS[i] for i in scores.argmin(1)]
        training += perf_counter()-start
        start = perf_counter()
        losses = np.zeros(2)
        for batch in (2*rep,2*rep+1):
            data = sample(43402,batch)
            r,p = data[:2]
            y = decode([split(r,p)]+[estimate(data,arm) for arm in winners])
            assert abs(y[0,0]-target(r[0],p[0]))<1e-12
            losses += abs(y[:,1:]-y[:,:1]).mean(0)/2
        testing += perf_counter()-start
        for j,arm in enumerate(ARMS):
            yield rep,j,*arm,*scores[:,j],*losses
    print(training,testing)


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('rep arm k type fast slow test_fast test_slow'.split())
        out.writerows(trial())
