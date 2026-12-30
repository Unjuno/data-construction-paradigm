import sys
import csv
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R428.run import choose,MODES,np,target
from R416.run import E,J,K,batch as power


def decode(p):
    w = p.reshape(-1,1,1)
    return power(.30*E+.70*((1-w)*J+w*K)).reshape(p.shape)


def trial():
    rate = 10
    for batch in range(32):
        mode,schedule,drift,change,jump,candidate,tie = [
            np.random.default_rng([429,rate,batch,i]) for i in range(7)]
        history = None
        totals = np.zeros((256,10))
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
            q = np.where(fast[:,None,:]^(MODES[state,:,None]<0),.95,.45)
            active = change.random(q.shape)<q
            two = jump.random(q.shape)<p[:,None,None]
            count = active.sum((1,2))
            full = np.divide((active&two).sum((1,2)),count,out=np.full(256,.5),where=count>0)
            estimates = [p,np.full(256,.5),full]
            for j,choice in enumerate((order[:,0],adaptive)):
                observe_two = positive[:,None,:]^(MODES[choice,:,None]<0)
                bits = active&(observe_two==two)
                margin = (bits&observe_two).sum((1,2))-(bits&~observe_two).sum((1,2))
                totals[:,j] += choice==state
                estimates.append(np.clip(.5+margin/(64*.70),0,1))
            history = bits
            params = np.column_stack(estimates)
            outputs = decode(params)
            assert abs(outputs[0,0]-target(.70,p[0]))<1e-12
            totals[:,2:6] += abs(params[:,1:]-params[:,:1])
            totals[:,6:] += abs(outputs[:,1:]-outputs[:,:1])
        for i,row in enumerate(totals):
            yield rate,batch,i,*row



if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('rate batch path match0 match1 pconst pfull prandom ponline yconst yfull yrandom yonline'.split())
        out.writerows(trial())
