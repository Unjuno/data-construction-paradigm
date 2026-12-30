import sys
import csv
from pathlib import Path
from time import perf_counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R216.run import np,laws,TRAIN,TEST,curricula,features,pairs,PERM,search


def replay(seed,tables,code,fid):
    start = perf_counter()
    rng = np.random.default_rng([216,seed,0])
    x,y,_ = np.split(curricula(rng,tables,np.repeat([0,1,0],4096))[1],3)
    E = pairs(x,64)-pairs(y,64)
    M = np.eye(4)[list(map(int,code[1:]))]
    assert fid in (0,5)
    p = PERM[-1]
    maps,n,gs,rs = search(seed,(E-E[np.ix_(p,p)])/2)
    np.testing.assert_array_equal(M,maps[1 if fid==5 else 0])
    rng = np.random.default_rng([216,seed,1])
    labels = np.repeat([0,1],4096)
    counts = curricula(rng,tables,labels)[1]
    w = rng.normal(size=(4,256))/.1
    b = rng.uniform(0,2*np.pi,256)
    heads = []
    for mask in ([M] if fid==5 else [M,maps[1]]):
        f = features(counts,mask,w,b)
        beta = np.linalg.solve(f.T@f+.001*len(f)*np.eye(256),f.T@(2*labels-1))
        heads.append((mask,beta))
    return heads,w,b,n,gs,rs,perf_counter()-start


def trial():
    old = np.genfromtxt(Path(__file__).resolve().parents[1]/'R216/crossed.csv',delimiter=',',names=True,dtype=None,encoding='utf8').reshape(3,32,2,2)
    tables = {p:laws(12,p) for p in TRAIN}
    locked = [replay(v['seed'].item(),tables,v['code'],v['fid']) for v in old[0,:,1,1]]
    for j,rho in enumerate(TEST):
        p = laws(32,rho)
        for row,(heads,w,b,n,gs,rs,setup) in zip(old[j],locked):
            start = perf_counter()
            seed = row[1,1]['seed'].item()
            rng = np.random.default_rng([216,seed,j+2])
            state = rng.integers(108,size=1024)
            counts = rng.multinomial(256,p[state])
            acc = [((features(counts,M,w,b)@beta>0)==state//54).mean() for M,beta in heads]
            assert acc[0]==row[1,1]['accuracy']
            yield [rho,seed,row[1,1]['fid'],row[0,1]['accuracy'],acc[0],acc[-1],
                   'm'+''.join(map(str,heads[-1][0].argmax(1))),n,gs,rs,setup,perf_counter()-start]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('rho seed fid single replay corrected code candidates greedy_s unused_s setup_s eval_s'.split())
        out.writerows(trial())
