import csv
import sys
from itertools import combinations
from pathlib import Path
from scipy.stats import binom
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R385.run import scan, np, TRUE, freeze, readout
from R387.run import indicators
from R388.run import scan as parity

STEPS = (1,2,4,8,16)


def maps(bits,hits):
    edges = list(combinations(range(16),2))
    flags = bits[:,[a for a,b in edges]]*bits[:,[b for a,b in edges]]
    delta = []
    for step in STEPS[:-1]:
        ix = [edges.index(tuple(sorted(((a+step)%16,(b+step)%16)))) for a,b in edges]
        delta.append(flags-flags[:,ix])
    layouts = [sum(1<<j for j in z) for z in combinations(range(16),4)]
    index = {z:i for i,z in enumerate(layouts)}
    transforms = {}
    for step in STEPS:
        scores = np.zeros_like(hits)
        for j in range(0,16,step):
            perm = [index[((z<<j)|(z>>(16-j)))&65535] for z in layouts]
            scores += hits[:,perm]
        transforms[step] = scores
    return np.hstack(delta),transforms


def select(counts,delta):
    net = counts@delta
    n = counts@np.abs(delta)
    small = (n-np.abs(net))//2
    p = np.minimum(1,2*binom.cdf(small,n,.5)).reshape(4,120).min(1)
    return next((s for s,v in zip(STEPS,p) if v>=.05/480),16),p


def trial():
    u,hit,aug,vu = scan(0)
    e,h,a,even,ve,bits,_ = parity()
    p,hp,_,vp = scan(4)
    assert np.array_equal(bits,indicators()) and np.array_equal(hit,h) and np.array_equal(hp,h)
    delta,transforms = maps(bits,hit)
    assert np.array_equal(transforms[1],aug) and np.array_equal(transforms[2],even)
    for seed in range(389000,389256):
        src = np.random.default_rng(seed).multinomial(8192,TRUE.ravel()/36864)
        policy = freeze(src.reshape(7,2))[2]
        for law,(prob,values,oracle) in enumerate(((u,vu,1),(e,ve,2),(p,vp,16))):
            rng = np.random.default_rng([389,seed,law])
            counts = rng.multinomial(512,prob.ravel()).reshape(prob.shape)
            step,tests = select(counts.sum(0),delta)
            risks = {s:readout(policy,counts,transforms[s],values) for s in {1,16,step,oracle}}
            yield [seed,law,step,*tests,*[risks[s] for s in (16,1,step,oracle)]]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed law step p1 p2 p4 p8 raw all chosen oracle'.split())
        out.writerows(trial())
