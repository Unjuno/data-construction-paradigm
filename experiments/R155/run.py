import csv
import sys
from pathlib import Path
from time import perf_counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R152.run import np,learn,scores,SLOTS,PERM,references,population
from R149.run import infer,simulate


from R153.run import align


from R153.run import draw
from scipy.special import softmax


def trial():
    start = perf_counter()
    models = [(s,list(learn(s))[:2],scores(s)) for s in range(15400,15432)]
    setup = perf_counter()-start
    for seed,(r,i),lik in models:
        for m in range(2):
            clock = perf_counter()
            _,z,_,v,b,y = draw(seed,m,155)
            hard = align(z,z,v,lik)[0]
            logits = lik[z].sum(1)
            ix = [np.flatnonzero(SLOTS[:3,1]==j).item() for j in SLOTS[:,1]]
            weights = softmax(logits[:,ix],axis=1)
            np.testing.assert_allclose(weights.sum(1),1)
            pred = np.column_stack([infer(p[z],b,*r[2:4]) for p in PERM])
            arms = [(weights*pred).sum(1),pred.mean(1),infer(hard,b,*r[2:4]),infer(z,b,*i[2:4])]
            yield [seed,m,*[np.mean((a-y)**2) for a in arms],setup,perf_counter()-clock]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        w = csv.writer(f,lineterminator='\n')
        w.writerow('seed law weighted equal hard invariant setup_s eval_s'.split())
        w.writerows(trial())
