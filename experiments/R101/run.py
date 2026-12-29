import csv
import sys
from pathlib import Path
from time import perf_counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R100.run import np,channel,evaluate,distribution,source


def trial():
    start = perf_counter()
    bank = Path(__file__).parents[1]/'R91/search.csv'
    design = np.genfromtxt(bank,delimiter=',',names=True,usecols=(4,6,8))
    row, = design[design['selected']==1]
    scale = row['source']/row['variance']
    p = distribution(4,4)[1]
    options = [distribution(b,24//b)[1] for b in (4,8)]
    grid = []
    for cutoff in range(-300,301,25):
        ch = channel(64,cutoff)
        four,eight,signal,adaptive,share = evaluate(ch,p,options,scale)
        grid.append((cutoff/100,*ch,(1-ch[0]+ch[1])/2,share,four,eight,signal,adaptive))
    selected = min(range(len(grid)),key=lambda i:grid[i][-1])
    elapsed = perf_counter()-start
    assert (np.diff(np.array(grid)[:,1:3],axis=0)<=1e-12).all()
    target = source()
    factor = target['target']/target['variance']/scale
    old = np.genfromtxt(Path(__file__).parents[1]/'R100/bit.csv',delimiter=',',names=True)
    assert abs(grid[12][-1]*factor-old['adaptive'][old['n']==64].item())<1e-14
    baseline = evaluate(np.array([.5,.5]),p,options,scale*factor)[3]
    for i,r in enumerate(grid):
        yield [*r,int(i==selected),*(x*factor for x in r[-4:]),baseline,elapsed]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('cutoff fp tp accuracy share src_four src_eight src_signal src_adapt chosen four eight signal adaptive none search_s'.split())
        out.writerows(trial())
