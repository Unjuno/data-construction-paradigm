import sys
import csv
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R61.run import LAWS,train,risks,np,policies,table

GROUPS = (1,8,64,512,1024,2048,4096,8192)


def trial():
    with open(Path(__file__).parents[1]/'R61/adaptation.csv') as f:
        prior = {(int(r['seed']),r['law']):r for r in csv.DictReader(f) if r['n']=='128'}
    paths = policies()['fixed8']
    locked = {s:train(s,paths) for s in range(6100,6132)}
    budgets = {8192,8191}|{8192-2048//m for m in GROUPS}
    losses = {}
    for budget in sorted(budgets):
        tab = dict(table(32,budget,8))
        for key,r in prior.items():
            models,threshold = locked[key[0]]
            assert abs(threshold-float(r['threshold']))<1e-14
            values = risks(tab,paths,models,key[1])
            frac = int(r['learned_count'])/128
            losses[key,budget] = frac*values[0]+(1-frac)*values[1]
            if budget==8192:
                np.testing.assert_allclose(values,[float(r['learned']),float(r['plugin'])],rtol=0,atol=1e-13)
                assert abs(losses[key,budget]-float(r['selected']))<1e-13
    for m in GROUPS:
        low,extra = divmod(8192*m-2048,m)
        assert low*m+extra+2048==8192*m
        transitions = 2048+2*(m*(low-8)+extra)
        for key,r in prior.items():
            risk = losses[key,low]
            if extra:
                risk += extra/m*(losses[key,low+1]-risk)
            yield *key,m,low,extra,transitions,risk,r['learned'],r['plugin']


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed law group low_reads extra_cases transitions selected learned plugin'.split())
        out.writerows(trial())
