import sys
import csv
from pathlib import Path
from time import perf_counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R213.run import np,source,train,features,posterior,ordered,A,B


def laws(L,rho):
    return np.stack([ordered(.5+k/(8*L),rho,[pair],m)
                     for pair in A+B for m in (0,1) for k in range(-4,5)])


def trial():
    src = source()
    old = np.genfromtxt(Path(__file__).resolve().parents[1]/'R213/source_only.csv',
                        delimiter=',',names=True,dtype=None,encoding='utf8').reshape(3,32,3)
    start = perf_counter()
    locked = [(s,*train(s,src)) for s in range(21300,21332)]
    setup = perf_counter()-start
    for L in (12,32):
        for j,rho in enumerate((.45,.6,.75)):
            p = laws(L,rho)
            for seed,_,_,_,w,b,models in locked:
                state = np.random.default_rng([214,seed]).integers(108,size=1024)
                rng = np.random.default_rng([214,seed,L,j])
                counts = np.zeros((1024,27),int)
                for n,extra in ((64,64),(256,192)):
                    start = perf_counter()
                    counts += rng.multinomial(extra,p[state])
                    gen = perf_counter()-start
                    for arm in (0,2):
                        M,beta,_ = models[arm]
                        assert 'm'+''.join(map(str,M.argmax(1)))==old['code'][0,seed-21300,arm]
                        start = perf_counter()
                        pred = features(counts,M,w,b)@beta[:,0]>0
                        infer = perf_counter()-start
                        start = perf_counter()
                        post = posterior(counts@M,np.log(p@M).T)
                        yield [L,rho,seed,n,arm,(pred==state//54).mean(),post.max(1).mean(),
                               (post.argmax(1)==state//54).mean(),setup,gen,infer,perf_counter()-start]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('scale rho seed n arm accuracy posterior informed setup_s gen_s infer_s audit_s'.split())
        out.writerows(trial())
