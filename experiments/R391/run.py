import csv
import sys
from fractions import Fraction as F
from pathlib import Path
root = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root))
from R389.run import np,scan,TRUE,freeze,readout


def trial():
    laws = [scan(h) for h in range(3)]
    with open(root/'R390/weak.csv') as f:
        old = {(int(r['seed']),int(r['h'])):r for r in csv.DictReader(f) if r['n']=='512'}
    for seed in range(390000,390256):
        policy = freeze(np.random.default_rng(seed).multinomial(8192,TRUE.ravel()/36864).reshape(7,2))[2]
        for h,(prob,hits,aug,values) in enumerate(laws):
            rng = np.random.default_rng([390,seed,h])
            counts = sum(rng.multinomial(n,prob.ravel()) for n in (128,384)).reshape(prob.shape)
            risks = [readout(policy,counts,(4-i)*16*hits+i*aug,values) for i in range(5)]
            assert [risks[0],risks[-1]]==[F(old[seed,h][k]) for k in ('raw','all')]
            yield [seed,h,*risks]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed h raw quarter half threequarters all'.split())
        out.writerows(trial())
