import csv
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R425.run import np,MODES,target,risks


def select(previous,order):
    if previous is None:
        return order[:,0]
    scores = ((MODES@(2*previous.astype(int)-1))**2).sum(2)
    rank = np.take_along_axis(scores,order,axis=1).argmin(1)
    return order[np.arange(len(order)),rank]


def trial():
    aligned,orthogonal,_,_ = risks()
    gap = target(.70,.55)-target(.70,.45)
    for start in range(4270000,4274096,256):
        # Both turnover laws share all underlying random draws.
        draws = np.stack([np.random.default_rng(s).random((20,168))
                          for s in range(start,start+256)])
        for refresh in (.10,1.):
            mode = np.zeros(256,int)
            previous = None
            for t,x in enumerate(draws.transpose(1,0,2)):
                order = x[:,:4].argsort(1)
                choices = np.stack([order[:,0],select(previous,order)])
                mode = np.where((t==0)|(x[:,4]<refresh),(4*x[:,5]).astype(int),mode)
                high = x[:,6]<.5
                drift = 2*(x[:,8:24].argsort(1)<8)-1
                temporal = 2*(x[:,24:40].argsort(1)<8)-1
                rates = .70+.25*MODES[mode,:,None]*drift[:,None,:]
                change = x[:,40:104].reshape(-1,4,16)<rates
                two = x[:,104:].reshape(-1,4,16)<np.where(high,.55,.45)[:,None,None]
                signs = MODES[choices,: ,None]*temporal[:,None,:]
                bits = change & ((signs>0)==two)
                previous = bits[1]
                assert previous.shape==(256,4,16)
                margin = (signs*bits).sum((2,3))
                loss = gap*abs(np.sign(margin)-(2*high.astype(int)-1))/2
                match = (choices==mode).astype(int)
                expected = np.where(match,aligned,orthogonal)
                for j in range(256):
                    yield start+j,refresh,t,mode[j],*choices[:,j],*expected[:,j],*loss[:,j]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed refresh t mode random online er eo lr lo'.split())
        out.writerows(trial())
