import sys
import csv
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R458.run import np,counts,normalize,adapt,distribution


def trial():
    auto = np.argsort((3*np.arange(16))%16)
    for b in range(16):
        q,c = counts(459,b,True)
        q = np.stack([q[0],q[1],q[0][:,auto]])
        c = np.stack([c[0],np.roll(c[0],8,axis=-1),c[0][:,auto]])
        s,w = adapt(c)
        assert (s==s[:1]).all()
        x = normalize(c/40)
        laws = np.stack([q,x,.75*x+.25/16,x+w[...,None]*(1/16-x)])
        assert np.allclose(laws[:,1],np.roll(laws[:,0],8,axis=-1))
        active = abs(laws[1:]-laws[0]).sum(-1)/2
        assert np.allclose(active,active[:,:1])
        y = distribution(laws)
        assert np.allclose(y[:,2],y[:,0][:,:,auto],rtol=0,atol=1e-12)
        risk = abs(y[1:]-y[0]).sum(-1)/2
        for i in range(256):
            yield b,i,s[0,i],w[0,i],*active[:,0,i],*risk[:,0,i],*risk[:,1,i]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('batch path s weight active0 activeF activeA base0 baseF baseA shift0 shiftF shiftA'.split())
        out.writerows(trial())
