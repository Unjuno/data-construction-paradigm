import sys
import csv
from pathlib import Path
from time import perf_counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R266.run import dual,np,DEN,product


def population():
    bits,mass = dual()
    p = mass/DEN
    edge = np.array([0,1,3,4])
    count = (bits[:,edge]!=bits[:,edge+1]).any(2).sum(1)
    index = bits[:,:,0]@(2**np.arange(5,-1,-1))
    single = np.stack([np.bincount(index,weights=v) for v in p])
    repeated = np.stack([np.outer(v,v).ravel() for v in single])
    words = np.array(list(product(range(2),repeat=6)))
    c = (words[:,edge]!=words[:,edge+1]).sum(1)
    pair = (5*c[:,None]+c).ravel()
    with open(Path(__file__).resolve().parents[1]/'R266/law.csv') as f:
        ref = next(csv.DictReader(f))
    for q,j,key in ((p,count,'dual'),(repeated,pair,'two')):
        delta = q[1]-q[0]
        assert abs(delta).sum()/2==float(ref[key])
        print(key,abs(delta).sum()/2,abs(np.bincount(j,weights=delta)).sum()/2)
    return (p,count),(repeated,pair)


def trial():
    data = population()
    for seed in range(28000,28128):
        rng = np.random.default_rng(seed)
        obs = np.zeros((2,2,4096),int)
        prev = 0
        for n in (512,2048,8192):
            start = perf_counter()
            scores = []
            for arm,(q,j) in enumerate(data):
                obs[arm] += np.stack([rng.multinomial(n-prev,v) for v in q])
                diff = obs[arm,1]-obs[arm,0]
                rule = np.bincount(j,weights=diff)>0
                delta = q[1]-q[0]
                scores.extend([delta[diff>0].sum(),delta[rule[j]].sum()])
            prev = n
            pooled = np.bincount(data[0][1],weights=obs[0].sum(0)).astype(int)
            shuffled = 2*rng.multivariate_hypergeometric(pooled,n)>pooled
            p,count = data[0]
            yield [seed,n,*scores,(p[1]-p[0])[shuffled[count]].sum(),perf_counter()-start]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed n raw_dual dual raw_repeat repeat shuffled seconds'.split())
        out.writerows(trial())
