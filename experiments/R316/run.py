import csv
import sys
from time import perf_counter
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R315.run import train,panel,validate,rank,np,risks,TEST
from R312.run import GAP,N,score

SHIFTS = np.array([-6,-4,-2,10,12,14,2,4,6])


def evaluate(z):
    start = np.arange(-25,26)
    idx = z[:,None,None]+SHIFTS[None,:,None]-start
    mask = np.zeros((len(TEST),N),bool)
    mask[np.arange(len(TEST))[:,None],np.array(TEST)] = True
    k = mask[:,idx%N].sum(1)
    assert (k.sum(2)==32).all()
    w = np.where(start%N<8,.1,.2/(N-8))
    return GAP/2*(1-(1-(1+15*k)/16.**k)@w)


def trial():
    for seed in range(316000,316064):
        start = perf_counter()
        layouts,hits,_,_ = train(seed)
        odd = validate(layouts,panel(seed+1000000,512),(1,3,5,7))
        ids = rank(hits)[0],rank(odd)[1],0
        cost = perf_counter()-start
        for arm,i in enumerate(ids):
            z = layouts[i]
            v = evaluate(z)
            np.testing.assert_allclose(v[:,-3:],risks(z,TEST),atol=1e-14)
            if seed==316000:
                np.testing.assert_allclose(v,[[score(z,s,d) for d in SHIFTS] for s in TEST],atol=1e-14)
            yield [seed,arm,i,*v.mean(0),cost]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed arm pair m6 m4 m2 p10 p12 p14 p2 p4 p6 search_s'.split())
        out.writerows(trial())
