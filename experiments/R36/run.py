import sys
import csv
from pathlib import Path
from time import perf_counter
from scipy.special import xlogy
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R34.run import np,phases,observations,partitions,risks


def select(x,y,masks):
    start = perf_counter()
    table = np.bincount(16*x+y,minlength=256).reshape(16,16)
    a = masks@table.sum(1)
    b = masks@table.sum(0)
    z = ((masks@table)*masks).sum(1)
    scores = np.zeros(len(masks))
    for v in (z,a-z,b-z,len(x)-a-b+z):
        scores += xlogy(v,v)
    for v in (a,b,len(x)-a,len(x)-b):
        scores -= xlogy(v,v)
    scores = (scores/len(x)+np.log(len(x)))/np.log(2)
    best = scores.argmax()
    return best,scores[best],perf_counter()-start


def views(seed,e):
    rng = np.random.default_rng(seed)
    ids = rng.integers(16,size=4096)
    phase,other = rng.integers(2,size=(2,4096))
    a,b = rng.random((2,4096))
    cdf = phases(e).cumsum(0)
    cdf[-1] = 1
    def draw(p,u):
        return (cdf[:,ids+16*p]<=u).sum(0)
    return draw(phase,a),draw(phase,b),draw(other,b)


def trial(seed,masks):
    start = perf_counter()
    x,y,z = views(seed,.1)
    generation = perf_counter()-start
    winners = [(n,name,*select(x[:n],v[:n],masks)) for n in (256,4096)
               for name,v in [('shared',y),('independent',z)]]
    mass,t = observations(.1)
    for n,name,i,mi,cost in winners:
        yield seed,n,name,2*(i+1),mi,risks(masks[i:i+1],mass,t)[0],cost,generation


if __name__=='__main__':
    masks = partitions()
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed n pairing mask mi mse search_s generation_s'.split())
        for seed in range(3600,3632):
            out.writerows(trial(seed,masks))
