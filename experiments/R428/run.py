import sys
import csv
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R427.run import select,MODES,np,target


def choose(history,order):
    if history is None:
        return order[:,0]
    a,b,c,d = 2*history.astype(int).transpose(1,0,2)-1
    vectors = np.stack([a+b+c+d,a-b+c-d,a+b-c-d,a-b-c+d],axis=1)
    scores = (vectors**2).sum(-1)
    ids = np.arange(len(order))
    k = scores[ids[:,None],order].argmin(1)
    choice = order[ids,k]
    assert np.array_equal(choice,select(history,order))
    return choice


def trial():
    gap = target(.70,.55)-target(.70,.45)
    for rate in (10,100):
        for batch in range(32):
            mode,schedule,drift,change,jump,candidate,tie = [
                np.random.default_rng([428,rate,batch,i]) for i in range(7)]
            history = None
            totals = np.zeros((256,4))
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
                high = candidate.integers(2,size=256)
                q = np.where(fast[:,None,:]^(MODES[state,:,None]<0),.95,.45)
                active = change.random(q.shape)<q
                two = jump.random(q.shape)<np.where(high,.55,.45)[:,None,None]
                for j,choice in enumerate((order[:,0],adaptive)):
                    observe_two = positive[:,None,:]^(MODES[choice,:,None]<0)
                    bits = active&(observe_two==two)
                    margin = (bits&observe_two).sum((1,2))-(bits&~observe_two).sum((1,2))
                    totals[:,j] += choice==state
                    totals[:,2+j] += gap*np.abs(high-(np.sign(margin)+1)/2)
                history = bits
            for i,row in enumerate(totals):
                yield rate,batch,i,*row


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('rate batch path match0 match1 loss0 loss1'.split())
        out.writerows(trial())
