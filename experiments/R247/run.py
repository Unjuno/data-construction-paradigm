import sys
import csv
from pathlib import Path
from time import perf_counter
from scipy.special import bdtr
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R233.run import menu,laws,np


from R245.run import sensors,distribution,DIRECT


from math import comb


def joint_mass(prob):
    zero = prob[:,0]
    positive = prob.copy()
    positive[:,0] = 0
    base = np.fft.rfft(positive,n=540)
    result = []
    for s in range(17):
        scale = comb(16,s)*zero**s
        mass = np.fft.irfft(base**(16-s),n=540)[:,:513]*scale[:,None]
        np.testing.assert_allclose(mass.sum(1),scale*(1-zero)**(16-s),atol=1e-11,rtol=0)
        result.append(mass)
    a = np.stack(result,axis=1)
    assert a.min()>-1e-12
    np.testing.assert_allclose(a.sum(1),distribution(prob,16),atol=1e-11,rtol=0)
    return a.clip(min=0)


def trial():
    targets = [laws(32,r) for r in (.35,.85)]
    for seed in range(24700,24764):
        start = perf_counter()
        maps = sensors(seed)[32:]
        halves,full,values = [],[],[]
        for p in targets:
            q = (p@maps)[:,:,1:3].sum(2)
            cdf = bdtr(np.arange(33),32,q[...,None]).reshape(32,6,2,9,33).mean((1,3))
            acc = (1-cdf[:,0]+cdf[:,1])/2
            local,glob = np.diff(cdf,axis=2,prepend=0).transpose(1,0,2)
            for prior in (.1,.9):
                prob = prior*local+(1-prior)*glob
                halves.append(prob)
                full.append(distribution(prob,16))
                values.append(acc)
        h = np.vstack(halves)
        v = np.vstack(values)/len(h)
        pooled = np.vstack(full).T@v
        joint = joint_mass(h).reshape(len(h),-1).T@v
        np.testing.assert_allclose(joint.reshape(17,513,33).sum(0),pooled,atol=1e-11)
        scores = [pooled[np.arange(513),DIRECT].sum(),pooled.max(1).sum(),
                  joint.max(1).sum(),v.max(1).sum()]
        assert np.min(np.diff(scores))>=-1e-10
        yield [seed,*scores,perf_counter()-start]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed direct pooled joint latent seconds'.split())
        out.writerows(trial())
