from pathlib import Path
from time import perf_counter
import csv
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R87.run import np,RATES,posterior_variance


def missing(d):
    p = .5+np.arange(-4,5)/64
    return 1-((1-(p*p+(1-p)**2)**d)**2).mean()


def trial():
    start = perf_counter()
    prior = np.genfromtxt(Path(__file__).parents[1]/'R87/gap.csv',delimiter=',',names=True)
    for n in (1,4,16,64):
        block = prior[prior['labels']==n]
        assert len(block)==6
        labels = posterior_variance(n)
        np.testing.assert_allclose(labels,block['variance'],atol=1e-12,rtol=0)
        for name,likelihood in [('paired',2*RATES*(1-RATES)),('shared',np.zeros(2)),
                                ('new_orientation',np.full(2,.5))]:
            v = posterior_variance(n,likelihood,missing(16))
            if name!='paired':
                assert abs(v-RATES.var())<1e-12
            yield [n,name,64*n,32*n,n if name!='shared' else 0,missing(16),v,
                   block['weight'].mean()*v,block['gap'].mean(),perf_counter()-start]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('episodes mechanism transitions midpoint_slots resets missing variance gap trusted cumulative_s'.split())
        out.writerows(trial())
