import sys
import csv
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R416.run import np,truth

MASKS = (np.arange(1,256)[:,None]>>np.arange(8))&1


def counts(coins,p):
    change,jump = coins
    d = (change<.75)*(1+(jump<p))
    return np.stack([(d==k).sum(1) for k in (1,2)],axis=1).ravel()


def train(rng):
    source = np.stack([counts(rng.random((2,4,256)),p) for p in (.2,.8)])
    rates = source@MASKS.T
    delta = rates[1]-rates[0]
    idx = [abs(delta).argmax(),rng.integers(255)]
    return idx,np.sign(delta[idx]),rates[:,idx].sum(0)


def trial():
    pair = (.45,.55)
    endpoints = list(map(truth,pair))
    mid = np.mean(endpoints)
    for seed in range(418100,418612):
        rng = np.random.default_rng(seed)
        idx,orientation,total = train(rng)
        coins = rng.random((2,4,16))
        for p,y in zip(pair,endpoints):
            x = counts(coins,p)
            assert x.sum()==(coins[0]<.75).sum()
            # Compare 64 transmitted bits with midpoint of two 1024-event rates.
            margins = orientation*(32*(MASKS[idx]@x)-total)
            full = x[1::2].sum()-x[::2].sum()
            preds = np.choose(1+np.sign(np.r_[margins,full]),[endpoints[0],mid,endpoints[1]])
            yield seed,p,idx[0]+1,idx[1]+1,y,mid,*preds


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed p mask random_mask truth binary learned random full'.split())
        out.writerows(trial())
