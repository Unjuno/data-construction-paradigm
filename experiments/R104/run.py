import sys
import csv
from pathlib import Path
from time import perf_counter
root = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root))
from R102.run import np,losses,distribution,source


def fit(p,options,ch):
    shifted = .75*ch+.25*ch[::-1]
    scores = np.zeros(3)
    four_mass = 0.
    for prob,nominal in [(1-ch,1-shifted),(ch,shifted)]:
        a,b = [losses(p,v,nominal) for v in options]
        choose = (a-b)@nominal<=0
        four_mass += (p[choose].sum(0)@np.repeat(nominal,2))/4
        cost = np.where(choose[:,None],a,b).sum(0)
        for i,e in enumerate((0,.25,.5)):
            scores[i] += .5*cost@((1-e)*prob+e*prob[::-1])
    return scores,four_mass


def trial():
    start = perf_counter()
    grid = np.genfromtxt(root/'R101/quantize.csv',delimiter=',',names=True,usecols=(0,1,2))
    bank = np.genfromtxt(root/'R91/search.csv',delimiter=',',names=True,usecols=(4,6,8))
    s, = bank[bank['selected']==1]
    scale = s['source']/s['variance']
    p = distribution(4,4)[1]
    options = [distribution(b,24//b)[1] for b in (4,8)]
    rows = []
    for cutoff,fp,tp in [('none',.5,.5),*grid]:
        risks,share = fit(p,options,np.array([fp,tp]))
        rows.append((cutoff,risks,share,scale*max(risks[:2])))
    best = min(range(len(rows)),key=lambda i:rows[i][-1])
    elapsed = perf_counter()-start
    row = source()
    target = row['target']/row['variance']
    old = np.genfromtxt(root/'R103/linkage.csv',delimiter=',',names=True)
    zero = old[old['cutoff']==0]
    ref = zero[zero['mismatch']==.25][0]
    for i,(cutoff,risks,share,worst) in enumerate(rows):
        if cutoff==0:
            assert abs(target*risks[1]-ref['tuned'])<1e-14
        if i==0:
            np.testing.assert_allclose(target*risks,ref['none'],atol=1e-14,rtol=0)
        yield [cutoff,4096 if i else 0,448 if i else 0,share,worst,int(i==best),
               *(target*risks),max(zero['frozen'][zero['mismatch']<=.25]),elapsed]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('cutoff aux_steps aux_resets four_share source_worst selected matched upper stress baseline search_s'.split())
        out.writerows(trial())
