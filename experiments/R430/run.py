import sys
import csv
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R428.run import choose,MODES,np,target
from R416.run import E,J,K,batch as power


def decode(pairs):
    a,b = np.stack(pairs,axis=1).reshape(-1,2).T
    assert np.all((a>=0)&(b>=0)&(a+b<=1+1e-14))
    return power(E+a[:,None,None]*(J-E)+b[:,None,None]*(K-E)).reshape(-1,len(pairs))


def split(r,p):
    return np.column_stack([r*(1-p),r*p])


def trial():
    rate = 10
    for batch in range(16):
        mode,schedule,drift,change,jump,candidate,tie,propensity = [
            np.random.default_rng([430,rate,batch,i]) for i in range(8)]
        history = None
        totals = np.zeros((256,9))
        state = mode.integers(4,size=256)
        for t in range(20):
            if t:
                state = np.where(mode.integers(100,size=256)<rate,
                                 mode.integers(4,size=256),state)
            order = tie.permuted(np.tile(np.arange(4),(256,1)),axis=1)
            adaptive = choose(history,order)
            index = np.tile(np.arange(16),(256,1))
            fast = drift.permuted(index,axis=1)<8
            positive = schedule.permuted(index,axis=1)<8
            p = candidate.uniform(.2,.8,256)
            r = propensity.uniform(.4,.8,256)
            q = r[:,None,None]+np.where(fast[:,None,:]^(MODES[state,:,None]<0),.19,-.19)
            active = change.random(q.shape)<q
            two = jump.random(q.shape)<p[:,None,None]
            count = active.sum((1,2))
            one = (active&~two).sum((1,2))
            second = count-one
            payload = (one<<7)|second
            unpack = np.column_stack([payload>>7,payload&127])
            assert (payload<2**14).all() and np.array_equal(unpack,np.column_stack([one,second]))
            estimates = [split(r,p),split(count/64,.5),unpack/64]
            for j,choice in enumerate((order[:,0],adaptive)):
                observe_two = positive[:,None,:]^(MODES[choice,:,None]<0)
                bits = active&(observe_two==two)
                margin = (bits&observe_two).sum((1,2))-(bits&~observe_two).sum((1,2))
                totals[:,j] += choice==state
                a = (bits&~observe_two).sum((1,2))
                b = (bits&observe_two).sum((1,2))
                totals[:,2+j] += a+b>32
                estimates.append(np.column_stack([a,b])/np.maximum(32,a+b)[:,None])
            history = bits
            estimates.append(split(r,np.clip(.5+margin/(64*r),0,1)))
            outputs = decode(estimates)
            assert abs(outputs[0,0]-target(r[0],p[0]))<1e-12
            totals[:,4:] += abs(outputs[:,1:]-outputs[:,:1])
        for i,row in enumerate(totals):
            yield rate,batch,i,*row



if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('rate batch path match0 match1 clip0 clip1 change full random online known'.split())
        out.writerows(trial())
