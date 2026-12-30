import csv
import sys
from time import perf_counter
from pathlib import Path
root = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root))
from R398.run import split,policy,np,TEST,TRUE,BLOCK,DEN,indicators
from R389.run import select,maps


def trial():
    laws = {h:split(h) for h in TEST}
    delta,transforms = maps(indicators(),laws[2][1])
    with open(root/'R398/split.csv') as f:
        old = iter(list(csv.DictReader(f)))
    for seed in range(398000,398008):
        rng = np.random.default_rng([seed,1])
        for rep in range(32):
            code = policy(rng)
            for h,(prob,hits,aug,values) in laws.items():
                row = next(old)
                assert (seed,rep,h)==tuple(int(row[k]) for k in ('seed','rep','h'))
                counts = rng.multinomial(512,prob.ravel()).reshape(prob.shape)
                start = perf_counter()
                step,p = select(counts.sum(0),delta)
                elapsed = perf_counter()-start
                raw = counts@hits
                oracle = (TRUE@values).max(1).sum()
                def risk(s):
                    reward = 0
                    pred = counts@transforms[s]
                    for m in code:
                        ix = [j for j in range(7) if m>>j&1]
                        z = pred[ix].sum(0)*513+raw[ix].sum(0)
                        reward += (BLOCK[m]@values[:,z==z.max()]).mean()
                    return (oracle-reward)/(16*DEN)
                assert abs(risk(16)-float(row['r8']))<1e-12
                yield [seed,rep,h,step,*p,row['learned'],row['constant'],risk(step),risk(8),elapsed]
    assert next(old,None) is None


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed rep h step p1 p2 p4 p8 learned constant subgroup half seconds'.split())
        out.writerows(trial())
