import sys
import csv
from pathlib import Path
from time import perf_counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R285.run import group,np,F


def statistics(obs):
    ends = np.array([1,0,1,0])
    adj = ends+np.array([1,1,-1,0])
    freq = (obs.sum(0)+obs.sum(1))/(2*obs.sum())
    scale = np.sqrt(np.clip((freq@ends-.25)*64/15,0,1))
    return scale,(freq@adj-.5)/.75


def decisions(p):
    change = np.array([0,1,2,2])
    ends = np.array([1,0,1,0])
    d = p[1]-p[0]
    tv = abs(d).sum()/2
    scores = np.array([d[v[:,None]==v].sum() for v in (ends,change%2)])
    np.testing.assert_allclose(scores.max(),tv,rtol=0,atol=1e-14)
    return scores


def trial():
    for i in (3,6,9):
        for j in (35,65):
            p = group(F(i,10),1-F(j,100)).astype(float)
            w = p.mean(0)
            scores = decisions(p)
            np.testing.assert_allclose(statistics(w),[i/10,i*j/1000],atol=1e-14)
            for seed in range(29456,29712):
                rng = np.random.default_rng([seed,i,j])
                obs = np.zeros((4,4),int)
                prev = 0
                for n in (64,512,4096):
                    start = perf_counter()
                    obs += rng.multinomial(n-prev,w.ravel()).reshape(4,4)
                    prev = n
                    s,u = statistics(obs)
                    idx = (2*u>np.array([s,1,i/10])).astype(int)
                    yield [seed,i,j,n,s,u,*scores[idx],scores.max(),perf_counter()-start]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed scale10 retention100 n estimate effective paired adjacent known oracle seconds'.split())
        out.writerows(trial())
