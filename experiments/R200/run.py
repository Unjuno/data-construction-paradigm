import csv
import sys
from pathlib import Path
from time import perf_counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R195.run import np,train,states,risk
from R194.run import MAP
from R131.run import probabilities

DESIGNS = {'same':[(1,1),(5,5)],'independent':[(1,1),(1,5),(5,1),(5,5)],
           'opposite':[(1,5),(5,1)],'constant':[(3,3)]}


def triple(p,rho,g,h):
    a = probabilities(p)
    def trans(d):
        return rho**d*np.eye(3)+(1-rho**d)*a
    raw = a[:,None,None]*trans(g)[:,:,None]*trans(h)[None,:,:]
    return raw.ravel()@MAP


def law(p,rho,gaps):
    q = np.mean([triple(p,rho,g,h) for g,h in gaps],axis=0)
    np.testing.assert_allclose(q.sum(),1,atol=1e-12)
    return q


def trial():
    start = perf_counter()
    w = train()
    for rho in (.45,.75):
        for j,(b,B,probs,y) in enumerate(states(32,rho,3)):
            mode = (j//2)%2
            p = .5+(j//4-4)/256
            for name,gaps in DESIGNS.items():
                if name!='constant':
                    np.testing.assert_allclose((np.array(gaps)==1).mean(0),.5)
                q = probs.copy()
                if mode==0:
                    q[:2] = law(p,rho,gaps)
                if name=='constant':
                    np.testing.assert_allclose(q,probs,atol=1e-12)
                loss,_ = risk(w,b,B,q,y)
                yield [rho,j,mode,name,*loss,perf_counter()-start]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('rho state law design original averaged pooled elapsed_s'.split())
        out.writerows(trial())
