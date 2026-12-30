import csv
import sys
from pathlib import Path
from time import perf_counter
from scipy.special import logsumexp,softmax
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R201.run import np,ordered,A,B

SIZES = (2,16,64,256)


def trial():
    for rho in (.45,.75):
        start = perf_counter()
        laws = np.stack([ordered(.5+k/256,rho,[pair],m)
                         for pair in A+B for m in range(2) for k in range(-4,5)])
        np.testing.assert_allclose(laws.sum(1),1)
        assert np.all(laws>0)
        ll = np.log(laws).T
        setup = perf_counter()-start
        for seed in range(20300,20332):
            rng = np.random.default_rng([seed,int(100*rho)])
            state = rng.integers(108,size=1024)
            label = state//54
            mode = state//9%2
            counts = np.zeros((len(state),27),dtype=int)
            for prev,n in zip((0,*SIZES),SIZES):
                start = perf_counter()
                counts += rng.multinomial(n-prev,laws[state])
                gen = perf_counter()-start
                assert (counts.sum(1)==n).all()
                start = perf_counter()
                logits = (counts@ll).reshape(-1,2,54)
                posterior = softmax(logsumexp(logits,axis=2),axis=1)
                score = posterior.max(1)
                correct = posterior.argmax(1)==label
                cost = perf_counter()-start
                yield [rho,seed,n,score.mean(),correct.mean(),
                       *[correct[mode==m].mean() for m in range(2)],setup,gen,cost]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('rho seed n posterior realized local global_acc setup_s gen_s likelihood_s'.split())
        out.writerows(trial())
