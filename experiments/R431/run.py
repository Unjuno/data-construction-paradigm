import csv
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R430.run import np,MODES,decode,target,split


def sample(prefix,batch):
    mode,drift,change,jump,mix,rate,order = [
        np.random.default_rng([prefix,batch,i]) for i in range(7)]
    index = np.tile(np.arange(16),(256,1))
    fast = drift.permuted(index,axis=1)<8
    state = mode.integers(4,size=256)
    p = mix.uniform(.2,.8,256)
    r = rate.uniform(.4,.8,256)
    q = r[:,None,None]+np.where(fast[:,None,:]^(MODES[state,:,None]<0),.19,-.19)
    active = change.random(q.shape)<q
    two = active&(jump.random(q.shape)<p[:,None,None])
    slots = order.permuted(np.broadcast_to(index[:,None,:],q.shape),axis=2)
    return r,p,active,two,slots


def trial():
    for batch in range(32):
        r,p,active,two,slots = sample(431,batch)
        params = [split(r,p)]
        clipped = []
        for k in (4,8,12,16):
            a = (active&(slots<k)).sum((1,2))/(4*k)
            b = (two&(slots>=k)).sum((1,2))/(64-4*k) if k<16 else a/2
            clipped.append(b>a)
            params.append(np.column_stack([a-np.minimum(a,b),np.minimum(a,b)]))
        one = active&~two
        counts = np.column_stack([(one&(slots<8)).sum((1,2)),(two&(slots>=8)).sum((1,2))])
        clipped.append(counts.sum(1)>32)
        params.append(counts/np.maximum(32,counts.sum(1))[:,None])
        params.append(np.column_stack([one.sum((1,2)),two.sum((1,2))])/64)
        clipped.append(np.zeros(256,bool))
        y = decode(params)
        assert abs(y[0,0]-target(r[0],p[0]))<1e-12
        for j,est in enumerate(params[1:]):
            for i in range(256):
                yield (batch,i,j,int(clipped[j][i]),abs(est[i].sum()-r[i]),
                       abs(est[i,1]-r[i]*p[i]),abs(y[i,j+1]-y[i,0]))


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('batch path arm clip rate mass mae'.split())
        out.writerows(trial())
