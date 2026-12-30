import sys
import csv
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R438.run import np,matrix,evolve


def predict(freq):
    opposite = (freq+np.roll(freq,2,axis=1))/2
    pooled = np.broadcast_to(freq.mean(1,keepdims=True),freq.shape)
    return evolve(matrix(np.stack([freq,opposite,pooled])))[:,:,0,0]


def trial():
    for b in range(16):
        rate,phase,change,jump = [np.random.default_rng([440,b,i]) for i in range(4)]
        r = rate.uniform(.4,.8,(256,1))
        shift = phase.integers(4,size=(256,1))
        p = np.array([.15,.15,.85,.85])[(np.arange(4)-shift)%4]
        truth = np.stack([np.broadcast_to(1-r,p.shape),r*(1-p),r*p],axis=-1)
        y,limit,common = predict(truth)
        assert np.allclose(limit,common,rtol=0,atol=1e-12)
        d = (change.random((256,4,1024))<r[:,:,None])*(1+(jump.random((256,4,1024))<p[:,:,None]))
        for n in (16,64,256,1024):
            freq = np.stack([(d[:,:,:n]==k).mean(2) for k in range(3)],axis=-1)
            pred = predict(freq)
            for i in range(256):
                yield b,i,n,shift[i,0],r[i,0],y[i],limit[i],*pred[:,i]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('batch path n phase rate truth limit rows opposite pooled'.split())
        out.writerows(trial())
