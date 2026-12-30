import csv
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R453.run import np,roots,recover,estimators,endpoints,check


def trial():
    for size in (4,8,16):
        for b in range(8):
            prior,events = [np.random.default_rng([454,size,b,i]) for i in range(2)]
            q = prior.dirichlet(np.ones(size),256)
            pair = np.stack([q,np.roll(q,size//2,axis=1)])
            z = np.fft.fft(pair)
            assert np.allclose(z[0]**2,z[1]**2)
            assert np.allclose(estimators(z**2,z**3)[1],pair,atol=1e-12,rtol=0)
            u = events.random((256,128,5))
            x = (u[...,None]>q.cumsum(1)[:,None,None,:-1]).sum(-1)
            raw = np.stack([x,(x+size//2)%size])
            def obs(s):
                d = raw[...,s].sum(-1)%size
                return np.fft.fft(np.stack([(d==j).mean(-1) for j in range(size)],axis=-1))
            args = obs(slice(2)),obs(slice(2,5))
            assert np.array_equal(args[0][0],args[0][1])
            ridge,root = estimators(*args)
            if size==4:
                assert np.allclose(ridge,recover(*args,.002)[0])
                assert np.allclose(root,roots(*args)[0])
            direct = np.stack([(raw==j).mean((2,3)) for j in range(size)],axis=-1)
            uniform = np.full_like(pair,1/size)
            laws = np.stack([pair,ridge,root,uniform,direct])
            y = endpoints(laws)
            check(laws[:,:,0],y[:,:,0])
            loss = abs(y[1:]-y[0]).mean(1)
            tv = abs(laws[1:]-pair).sum(-1).mean(1)/2
            for i in range(256):
                yield size,b,i,*loss[:,i],*tv[:,i],abs(z[0,i,1:]).mean()


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('size batch path ridge root uniform direct tvR tvRoot tvU tvD strength'.split())
        out.writerows(trial())
