import csv
import sys
from pathlib import Path
from time import perf_counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R98.run import distribution,np,source


def losses(p,v,likelihood):
    out = np.zeros((len(p),2))
    weights = np.repeat(likelihood,2)
    for start in range(0,len(p),32):
        block = p[start:start+32,None,:]*v[None,:,:]
        joint = block*weights
        high = joint[:,:,1::2].sum(2)/joint.sum(2)
        for i in range(2):
            # Given family i, both rates have probability one half.
            out[start:start+len(block),i] = .5*.45**2*(
                block[:,:,2*i]*high**2+block[:,:,2*i+1]*(1-high)**2).sum(1)
    return out


def freeze():
    bank = np.genfromtxt(Path(__file__).parents[1]/'R101/quantize.csv',delimiter=',',names=True)
    p = distribution(4,4)[1]
    options = [distribution(b,24//b)[1] for b in (4,8)]
    row = source()
    scale = row['target']/row['variance']
    costs = np.zeros((2,2,2))
    for j,threshold in enumerate((0,-1.25)):
        r, = bank[bank['cutoff']==threshold]
        ch = np.array([r['fp'],r['tp']])
        for bit,likelihood in enumerate((1-ch,ch)):
            a,b = [losses(p,v,likelihood) for v in options]
            choose = (a-b)@likelihood<=0
            costs[j,bit] = scale*np.where(choose[:,None],a,b).sum(0)
        replay = .5*((1-ch)@costs[j,0]+ch@costs[j,1])
        assert abs(replay-r['adaptive'])<1e-14
    return costs


def trial():
    start = perf_counter()
    costs = freeze()
    v = distribution(8,1)[1].reshape(-1,2,2).mean(2)
    score = np.rint(100*np.log(v[:,1]/v[:,0])).astype(int)
    setup = perf_counter()-start
    for seed in range(10200,10232):
        rng = np.random.default_rng(seed)
        for family in (0,1):
            clock = perf_counter()
            ids = rng.choice(len(v),size=(4096,64),p=v[:,family])
            total = score[ids].sum(1)
            coin = rng.random(len(total))<.5
            elapsed = perf_counter()-clock
            for j,cutoff in enumerate((0,-125)):
                bit = ((total>cutoff)|((total==cutoff)&coin)).astype(int)
                yield [seed,family,cutoff,bit.mean(),(bit==family).mean(),
                       costs[j,bit,family].mean(),setup,elapsed]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed beta cutoff bit accuracy risk setup_s shared_s'.split())
        out.writerows(trial())
