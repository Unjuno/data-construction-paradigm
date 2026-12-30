import sys
import csv
from itertools import combinations,islice
from time import perf_counter
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R304.run import panels,select,np,risk


def local(x):
    r,c = np.nonzero(x)
    end = np.zeros(len(x),int)
    np.maximum.at(end,r,c)
    distance = end[r]-c
    assert np.all(distance<4)
    masks = np.zeros(len(x),int)
    np.bitwise_or.at(masks,r,1<<distance)
    hist = np.bincount(16*end+masks,minlength=16*x.shape[1])
    reward = np.array([[(i&j).bit_count()>=2 for j in range(16)] for i in range(16)])
    return hist.reshape(-1,16)@reward


def solve(x,budget=8):
    scores = local(x)
    states = {(0,0):(0,())}
    visits = 0
    for i,row in enumerate(scores):
        nxt = {}
        for (used,mask),(neg,path) in states.items():
            for bit in (0,1):
                k = used+bit
                if k>budget or k+len(scores)-i-1<budget:
                    continue
                window = 2*mask+bit
                key = k,window&7
                candidate = neg-row[window],path+((i,) if bit else ())
                if key not in nxt or candidate<nxt[key]:
                    nxt[key] = candidate
        visits += len(nxt)
        states = nxt
    neg,path = min(states.values())
    return np.array(path),-neg,visits


def exhaustive(x):
    marks,num = np.unique(x[x.sum(1)>=2],axis=0,return_counts=True)
    bits = marks@(1<<np.arange(x.shape[1]))
    it = combinations(range(x.shape[1]),8)
    best = -1
    while chunk:=list(islice(it,8192)):
        masks = (1<<np.array(chunk)).sum(1)
        overlap = masks[:,None]&bits
        score = ((overlap&(overlap-1))!=0)@num
        if score.max()>best:
            best = score.max()
            path = chunk[score.argmax()]
    return path


def trial():
    for seed in range(306000,306128):
        rng = np.random.default_rng(seed)
        x = panels(rng)[1]
        train = np.vstack((x[:1024,:24],x[1024:,8:]))
        start = perf_counter()
        pair = select(rng,train)+12
        pair_s = perf_counter()-start
        start = perf_counter()
        dp,hits,visits = solve(train)
        dp_s = perf_counter()-start
        if seed<306002:
            np.testing.assert_array_equal(dp,exhaustive(train))
        for arm,z in enumerate((pair,dp)):
            count = (train[:,z].sum(1)>=2).sum()
            assert count<=hits and (arm==0 or count==hits)
            scores = [risk(z-12,shift=d) for d in (0,8,2,4,6)]
            yield [seed,arm,','.join(map(str,z-12)),count,visits,*scores,pair_s,dp_s]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed arm offsets count visits zero eight two four six pair_s dp_s'.split())
        out.writerows(trial())
