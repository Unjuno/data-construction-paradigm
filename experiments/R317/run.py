import sys
import csv
from pathlib import Path
from time import perf_counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R316.run import train,validate,panel,rank,TEST,SHIFTS,np,score,N,GAP,evaluate

SITES = np.arange(-16,20)


def calibration(seed,z):
    rng = np.random.default_rng([317,seed])
    shape = (len(TEST),len(SHIFTS),16,1)
    start = rng.integers(8,size=shape)
    start += 8*(rng.random(shape)>=.8)*rng.integers(1,N//8,size=shape)
    wide = rng.random(shape)<.5
    rel = (SITES+SHIFTS[None,:,None,None]-start)%N
    flag = rel==0
    for j in range(1,4):
        flag |= wide & (rel==np.array(TEST)[:,j,None,None,None])
    obs = flag & (rng.integers(16,size=rel.shape)!=0)
    count = obs.sum(3).cumsum(2)
    total = (obs@SITES).cumsum(2)
    translate = np.where(count>0,np.rint(total/np.maximum(count,1)-z.mean()),0)
    idx = [0,3,15]
    return translate[:,:,idx].astype(int),count[:,:,idx]==0


def audit(z,shift):
    # Count starts yielding k hits for each query schedule via sorted duplicates.
    starts = (z[None,None,:,None]+shift[:,:,None,None]-np.array(TEST)[:,None,None,:])%N
    starts = starts.reshape(len(TEST),len(SHIFTS),32)
    k = (starts[:,:,:,None]==starts[:,:,None,:]).sum(3)
    weight = np.where(starts<8,.1,.2/(N-8))
    return GAP/2*(1-((1-(1+15*k)/16.**k)*weight/k).sum(2))


def trial():
    for seed in range(317000,317064):
        start = perf_counter()
        layouts,_,_,_ = train(seed)
        z = layouts[rank(validate(layouts,panel(seed+1000000,512),(1,3,5,7)))[1]]
        search = perf_counter()-start
        start = perf_counter()
        moves,silent = calibration(seed,z)
        cal = perf_counter()-start
        base = evaluate(z)
        control = evaluate(z)[:,7]
        for j,n in enumerate((1,4,16)):
            adjusted = SHIFTS+moves[:,:,j]
            adapted = audit(z,adjusted)
            wrong = audit(z,SHIFTS+np.roll(moves[:,:,j],1,axis=1))
            if seed==317000:
                np.testing.assert_allclose(adapted,[[score(z,s,d) for d in ds]
                                          for s,ds in zip(TEST,adjusted)],atol=1e-14)
            for k,d in enumerate(SHIFTS):
                yield [seed,n,d,base[:,k].mean(),adapted[:,k].mean(),wrong[:,k].mean(),
                       control.mean(),silent[:,k,j].mean(),search,cal]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed n shift base adapted wrong known silent search_s cal_s'.split())
        out.writerows(trial())
