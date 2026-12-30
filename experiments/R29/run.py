import csv
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R28.run import event_chain, np, binom, world, probs, risk


def trial(n,b):
    p,t = world(n)
    q,z = probs(p,b)
    step = event_chain()
    states = np.empty((257,16))
    states[0] = np.eye(16)[0]
    for i in range(256):
        states[i+1] = states[i]@step
    for parity in (0,1):
        for offset in (0,1):
            trials = np.r_[np.full(8,64*n//b if parity else 64*n),np.full(8,64*n//b)]
            prob = np.r_[q[:8] if parity else p,z[8:]*offset]
            mass = states.T@binom.pmf(np.arange(257)[:,None],trials,prob)
            paired = mass.copy()
            paired[:,8:] = np.eye(16)[:,0,None]
            yield [n,b,parity,offset,risk((mass+paired)/2,t),abs(mass.sum(0)-1).max()]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('n b parity offset mse residual'.split())
        for j in range(5,11):
            for b in (2**j,4**j//8):
                out.writerows(trial(4**j,b))
