import csv
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R441.run import np,estimate,ratio,PAIRS,matrix,evolve


def choose(x,order):
    scores = ((x[:,None]-x[:,PAIRS])**2).sum(2)
    ids = np.arange(len(x))
    return order[ids,scores[ids[:,None],order].argmin(1)]


def trial():
    ids = np.arange(256)
    for b in range(16):
        rates,jumps,change,jump,tie = [np.random.default_rng([442,b,i]) for i in range(5)]
        def balanced(rng,lo,hi):
            return rng.permuted(np.tile([lo,lo,hi,hi],(256,1)),axis=1)
        r = balanced(rates,.4,.8)
        p = balanced(jumps,.15,.85)
        order = tie.permuted(np.tile(np.arange(3),(256,1)),axis=1)
        ro,po = choose(r,order),choose(p,order)
        truth = np.stack([1-r,r*(1-p),r*p],axis=-1)
        y = evolve(matrix(truth))[:,0,0]
        d = (change.random((256,4,256))<r[:,:,None])*(1+(jump.random((256,4,256))<p[:,:,None]))
        for n in (16,64,256):
            f = np.stack([(d[:,:,:n]==k).mean(2) for k in range(3)],axis=-1)
            j,groups,joint,common = estimate(f,order)
            k = choose(1-f[:,:,0],order)
            rate = 1-groups[ids,k,:,0]
            prob = ratio(joint)
            separate = np.stack([1-rate,rate*(1-prob),rate*prob],axis=-1)
            assert np.allclose(groups.sum(2),f.sum(1)[:,None])
            assert np.allclose(separate.sum(2),1)
            assert np.allclose(separate[:,:,0].sum(1),f[:,:,0].sum(1))
            assert np.allclose(separate[j==k],joint[j==k])
            predictions = evolve(matrix(np.stack([f,joint,common,separate])))[:,:,0,0]
            for i in ids:
                yield b,i,n,ro[i],po[i],k[i],j[i],y[i],*predictions[:,i]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('batch path n ro po rate jump truth rows joint common separate'.split())
        out.writerows(trial())
