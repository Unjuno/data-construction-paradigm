import sys
import csv
from pathlib import Path
from time import perf_counter
from scipy.special import bdtr
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R233.run import menu,laws,np


from R245.run import sensors,distribution,DIRECT


def trial():
    targets = [laws(32,r) for r in (.35,.85)]
    i,j = np.triu_indices(257)
    weight = np.where(i==j,1.,2.)
    for seed in range(24600,24664):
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
                halves.append(distribution(prob,8))
                full.append(distribution(prob,16))
                values.append(acc)
        h = np.vstack(halves)
        v = np.vstack(values)/len(h)
        pooled = np.vstack(full).T@v
        joint = ((h[:,i]*h[:,j])*weight).T@v
        recovered = np.zeros_like(pooled)
        np.add.at(recovered,i+j,joint)
        np.testing.assert_allclose(recovered,pooled,rtol=0,atol=1e-12)
        scores = [pooled[np.arange(513),DIRECT].sum(),pooled.max(1).sum(),
                  joint.max(1).sum(),v.max(1).sum()]
        assert np.min(np.diff(scores))>=-1e-10
        yield [seed,*scores,perf_counter()-start]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed direct pooled split latent seconds'.split())
        out.writerows(trial())
