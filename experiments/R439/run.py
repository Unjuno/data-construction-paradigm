import sys
import csv
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R438.run import np,matrix,evolve

PAIRS = np.array([[1,0,3,2],[2,3,0,1],[3,2,1,0]])


def data(rep,split,pattern,prefix=439):
    rate,phase,change,jump,walk = [np.random.default_rng([prefix,rep,split,i]) for i in range(5)]
    r = rate.uniform(.4,.8,(256,1))
    shift = phase.integers(4,size=(256,1))
    p = np.array(pattern)[(np.arange(4)-shift)%4]
    truth = np.stack([np.broadcast_to(1-r,p.shape),r*(1-p),r*p],axis=-1)
    d = (change.random((256,4,16))<r[:,:,None])*(1+(jump.random((256,4,16))<p[:,:,None]))
    freq = np.stack([(d==k).mean(2) for k in range(3)],axis=-1)
    grouped = (freq[:,None]+freq[:,PAIRS])/2
    assert (grouped.sum(2)==freq.sum(1)[:,None]).all()
    pool = np.repeat(freq.mean(1,keepdims=True),4,axis=1)
    mats = matrix(np.concatenate([grouped,freq[:,None],pool[:,None],truth[:,None]],axis=1))
    assert np.allclose(mats.sum(-1),1)
    if split:
        return evolve(mats)[:,:,0,0]
    state = np.zeros((256,16),int)
    for _ in range(8):
        active = walk.random(state.shape)<.25*r
        two = walk.random(state.shape)<p[np.arange(256)[:,None],state]
        state = (state+active*(1+two))%4
    return evolve(mats[:,:3],3)[:,:,0,0],(state==0).mean(1)


def trial():
    alt = [.15,.85,.15,.85]
    for rep in range(64):
        y,label = data(rep,0,alt)
        scores = ((y-label[:,None])**2).mean(0)
        best = scores.argmin()
        for j,pattern in enumerate((alt,[.15,.15,.85,.85])):
            pred = data(rep,1,pattern)
            losses = abs(pred[:,:5]-pred[:,5:]).mean(0)
            yield rep,j,best,*scores,*losses,losses[best]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('rep pattern best s0 s1 s2 m0 m1 m2 rows pool chosen'.split())
        out.writerows(trial())
