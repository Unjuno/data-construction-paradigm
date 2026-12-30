import csv
import sys
from pathlib import Path
from time import perf_counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R127.run import np,short,likelihood,choose,labels,audit

SIZES = (4,6,8)
TEST = (44,48)


def simulate(rng,L,n):
    p = np.repeat(.5+np.arange(-4,5)/(8*L),4)[:,None]
    rho = np.tile([0.,0.,.6,.6],9)[:,None]
    first = np.tile([True,False],18)[:,None]
    pos = np.zeros((36,n),dtype=np.int16)
    hit = np.zeros_like(pos,dtype=bool)
    for i in range(L*L//2):
        fresh = rng.binomial(2,p,size=pos.shape)
        pair = fresh if i==0 else np.where(rng.random(pos.shape)<rho,pair,fresh)
        up = (pair==2)|((pair==1)&first)
        hit |= pos+np.where(up,1,-1)>=L-1
        pos += 2*(pair-1)
    return hit.reshape(18,2,n)


def forms(L):
    p = short(L)[0]
    out = []
    for k in range(65):
        m = likelihood(p,64,k)
        np.testing.assert_allclose(m.sum(1),1,atol=1e-12,rtol=0)
        mass = m.sum(0)
        post = np.divide(m,mass,out=np.zeros_like(m),where=mass>0)
        out.append(post@m.T/18)
    return np.array(out)


def quadratic(a,f):
    return np.sum(f*(a@f),axis=(-2,-1))/2


def forecasts(paths,n,L):
    table = paths[:,:,:,:n].mean(-1)
    slope,offset = np.polyfit(1/np.array(SIZES),table.reshape(3,36),1)
    return table[-1],np.clip(offset+slope/L,0,1).reshape(18,2)


def lock(seed,mat):
    start = perf_counter()
    rng = np.random.default_rng(seed)
    paths = np.stack([simulate(rng,L,2048) for L in SIZES])
    shared = perf_counter()-start
    for L in TEST:
        for n in (128,2048):
            clock = perf_counter()
            fits = forecasts(paths,n,L)
            cost = perf_counter()-clock
            for arm,f in zip(('frozen','affine'),fits):
                clock = perf_counter()
                j = choose(quadratic(np.eye(18)/18-mat[L],f))
                yield seed,L,n,arm,f,j,shared,cost,perf_counter()-clock


if __name__=='__main__':
    start = perf_counter()
    mat = {L:forms(L) for L in TEST}
    setup = perf_counter()-start
    rows = [row for s in range(12800,12832) for row in lock(s,mat)]
    start = perf_counter()
    truth = {L:labels(L) for L in TEST}
    ref = perf_counter()-start
    with open(sys.argv[1],'x') as file:
        out = csv.writer(file,lineterminator='\n')
        out.writerow('seed L paths arm partner table optimum regret bias total setup_s train_s fit_s select_s reference_s audit_s'.split())
        for seed,L,n,arm,f,j,shared,cost,select in rows:
            clock = perf_counter()
            y = truth[L]
            values = quadratic(np.eye(18)/18-mat[L],y)
            bias = quadratic(mat[L][j],f-y)
            total = values[j]+bias
            b,r = audit(likelihood(short(L)[0],64,j),y,f)
            np.testing.assert_allclose([b,r],[bias,total],atol=1e-11,rtol=0)
            out.writerow([seed,L,n,arm,j,np.mean((f-y)**2),values.min(),values[j]-values.min(),
                          bias,total,setup,shared,cost,select,ref,perf_counter()-clock])
