import sys
import csv
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R34.run import np,phases,world,observations,loss,decoder


def targets(e=.1,n=1024):
    p,_ = world(n)
    _,terminal = observations(e,n)
    q = 2*p*(1-p)
    a,b = np.r_[q,e*q],np.r_[q,q]
    t = dict(terminal=np.tile(terminal,2),original=np.r_[a,b],opposite=np.r_[b,a],
             rate=np.tile(p,4),law=np.tile(np.repeat([0,1],8),2),phase=np.repeat([0,1],16))
    assert all(np.all((v>=0)&(v<=1)) for v in t.values())
    hist = np.histogram2d(t['phase'],t['rate'],bins=(2,8))[0]
    assert np.all(hist==2)
    return t


def bit(mask):
    return (mask>>np.arange(16))&1


def trial():
    mass = phases(.1)
    with open(Path(__file__).parents[1]/'R36/sampled.csv') as f:
        entries = [r for r in csv.DictReader(f) if r['n']=='4096']
    for name,t in targets().items():
        full = loss(mass,t,decoder(mass,t))
        yield 0,'full',name,full,full/t.var()
        yield 0,'constant',name,t.var(),1
        for r in entries:
            v = bit(int(r['mask']))
            m = np.stack((1-v,v))@mass
            err = loss(m,t,decoder(m,t))
            assert full-1e-12<=err<=t.var()+1e-12
            if name=='terminal':
                assert abs(err-float(r['mse']))<1e-12
            yield r['seed'],r['pairing'],name,err,err/t.var()


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed method target mse normalized'.split())
        out.writerows(trial())
