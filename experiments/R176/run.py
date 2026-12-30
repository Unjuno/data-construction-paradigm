import csv
import sys
from pathlib import Path
from time import perf_counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R167.run import np,batch,EQ


def moments(x):
    f = x[:,3:13]
    mean = f@EQ
    var = (f@(EQ**2)-mean**2)*4/3
    samples = np.repeat(np.tile(EQ,len(x)),np.rint(4*f).astype(int).ravel()).reshape(-1,4)
    np.testing.assert_allclose(var,samples.var(1,ddof=1),atol=1e-12)
    return np.column_stack([mean,var])


def trial(seed):
    start = perf_counter()
    left,right = [moments(batch(seed,12,0,4096,p)[0]).mean(0) for p in (.3,.9)]
    slope = (right[1]-left[1])/(right[0]-left[0])
    fit = perf_counter()-start
    start = perf_counter()
    rows = []
    for split,p in [(172,.45),(173,.75)]:
        x,_,m = batch(seed,32,split,4096,p,np.zeros((9,2,2)))
        rows.append(np.column_stack([moments(x),m]))
    data = np.vstack(rows)
    shuffled = np.random.default_rng([172,seed]).permutation(data)
    flips = np.random.default_rng([175,seed]).random(len(data))<.25
    assert abs(flips.mean()-.25)<.04
    tags = np.logical_xor(shuffled[:,2],flips)
    ordered = shuffled[np.argsort(tags,kind='stable')]
    for j,row in enumerate((data,ordered)):
        z,v = row[:,:2].reshape(-1,64,2).mean(1).T
        residual = v-left[1]-slope*(z-left[0])
        cov = np.cov(z,residual)[0,1]
        yield [seed,j,slope,cov,abs(cov),fit,perf_counter()-start]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed law_order slope cov score fit_s cumulative_s'.split())
        for seed in range(17600,17632):
            out.writerows(trial(seed))
