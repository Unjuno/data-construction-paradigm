import sys
from pathlib import Path
from itertools import permutations
from time import perf_counter
import csv
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R145.run import np,lock,inputs,joint,losses,references,predict,histogram
from R133.run import population


def channels(p):
    seq = np.indices((3,3,3)).reshape(3,-1).T
    ids = [seq[:,idx]@np.array([9,3,1]) for idx in permutations(range(3))]
    reverse = p[:,ids[-1]]
    scrambled = np.mean([p[:,i] for i in ids],axis=0)
    group = np.sort(seq,axis=1)
    same = (group[:,None,:]==group[None,:,:]).all(2)
    np.testing.assert_allclose(reverse,p,atol=1e-14,rtol=0)
    np.testing.assert_allclose(scrambled,p@(same/same.sum(1,keepdims=True)),atol=1e-14,rtol=0)
    return dict(aligned=p,reversed=reverse,scrambled=scrambled)


def tv(p):
    return abs(p[::2]-p[1::2]).sum(1).mean()/2


def trial():
    clock = perf_counter()
    locked = [r for seed in range(14600,14632) for r in lock(seed) if r[3]]
    training = perf_counter()-clock
    counts,mult = histogram(16,4)
    laws = channels(population(32))
    table = references(32)
    for seed,arm,j,_,masks,model,*_ in locked:
        t,d = masks[[0,j+1]]
        clock = perf_counter()
        preds = [predict(model,inputs(counts,o)) for o in (1,-1)]
        pred_s = perf_counter()-clock
        for name,v in laws.items():
            start = perf_counter()
            m,prob = joint(v,t,d,counts,mult)
            result = np.mean([losses(m,table[:,i,:].reshape(-1),pred)[1] for i,pred in enumerate(preds)],0)
            yield [seed,arm,name,*result[:3],tv(v),tv(prob),training,pred_s,perf_counter()-start]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed arm sensor mse base excess raw_tv bit_tv training_s predict_s audit_s'.split())
        out.writerows(trial())
