import sys
import csv
from pathlib import Path
from time import perf_counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R34.run import phases,observations,select,risks,np


def trial(e):
    shared = phases(e)
    independent = (shared[:,:16]+shared[:,16:])/2
    start = perf_counter()
    locks = [(name,src,select(src)) for name,src in
             [('shared',shared),('independent',independent)]]
    cost = perf_counter()-start
    m,t = observations(e)
    np.testing.assert_allclose(independent,m,atol=1e-12)
    for name,src,(masks,score,i) in locks:
        bit = masks[i]
        p = bit@shared
        q = bit@independent
        phase_cov = np.mean((p[:16]-p[16:])**2)/4
        np.testing.assert_allclose(p.var()-q.var(),phase_cov,atol=1e-12)
        v = np.stack((1-bit,bit))
        joint = v@(src@src.T/src.shape[1])@v.T
        marginal = joint.sum(0)
        direct = np.sum(joint*np.log2(joint/np.outer(marginal,marginal)))
        assert abs(direct-score[i])<1e-12
        yield e,name,2*(i+1),score[i],phase_cov,risks(masks[i:i+1],m,t)[0],cost


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('e pairing mask mi phase_cov mse search_s'.split())
        for e in (0,.1,.5,1):
            out.writerows(trial(e))
