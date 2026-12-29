import sys
import csv
from pathlib import Path
from time import perf_counter
from scipy.fft import next_fast_len,rfft,irfft
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R98.run import np,distribution,risk,normalized,source


def channel(n,threshold=0):
    v = distribution(8,1)[1].reshape(-1,2,2).mean(2)
    score = np.log(v[:,1]/v[:,0])
    assert abs(v.max(1).sum()/2-(.5+abs(v[:,1]-v[:,0]).sum()/4))<1e-12
    ids = np.rint(score*100).astype(int)
    out = []
    for p in v.T:
        hist = np.bincount(ids-ids.min(),weights=p)
        length = n*(len(hist)-1)+1
        size = next_fast_len(length)
        prob = irfft(rfft(hist,size)**n,size)[:length]
        assert abs(prob.sum()-1)<1e-10 and abs(prob[prob<0].sum())<1e-10
        tie = threshold-n*ids.min()
        assert 0<=tie<len(prob)
        out.append(prob[tie+1:].sum()+prob[tie]/2)
    return np.array(out)


def evaluate(ch,p,options,weight):
    fixed = np.zeros(2)
    signal = adaptive = share = 0.
    for likelihood in (1-ch,ch):
        joint = p*np.repeat(likelihood,2)/4
        mass = joint.sum(1)
        post = normalized(joint)
        costs = np.array([risk(post,v) for v in options])*mass*weight
        fixed += costs.sum(1)
        signal += costs.sum(1).min()
        adaptive += costs.min(0).sum()
        share += mass[costs[0]<=costs[1]].sum()
    return *fixed,signal,adaptive,share


def trial():
    start = perf_counter()
    p = distribution(4,4)[1]
    options = [distribution(b,24//b)[1] for b in (4,8)]
    row = source()
    weight = row['target']/row['variance']
    old = np.genfromtxt(Path(__file__).parents[1]/'R99/diagnostic.csv',delimiter=',',names=True)
    a = old[old['accuracy']==.9]
    ref = a['joint_mass']@np.minimum(a['four'],a['eight'])
    assert abs(evaluate(np.array([.1,.9]),p,options,weight)[3]-ref)<1e-14
    for n in (1,8,16,32,64,128):
        ch = channel(n)
        scores = evaluate(ch,p,options,weight)
        yield [n,64*n,7*n,*ch,(1-ch[0]+ch[1])/2,*scores,perf_counter()-start]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('n transitions resets fp tp accuracy four eight signal adaptive share cumulative_s'.split())
        out.writerows(trial())
