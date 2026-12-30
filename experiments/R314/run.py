import csv
import sys
from itertools import combinations
from pathlib import Path
from time import perf_counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R313.run import np,SHAPES,panel,mixed,expected,HELD,risks

BANK = SHAPES+((0,1,2,6),(0,2,3,5),(0,2,4,6),(0,3,5,7),(0,1,4,5),(0,2,6,7))
PAIRS = list(combinations(range(len(BANK)),2))
TEST = [s for s in HELD if s not in BANK]
assert len(TEST)==27 and not set(TEST)&set(BANK)


def train(seed):
    start = perf_counter()
    data = panel(seed)
    val = panel(seed+1000000,512)
    bank = [mixed(*data,s) for s in BANK]
    valid = [mixed(val[0],val[1],data[2],s) for s in BANK]
    setup = perf_counter()-start
    start = perf_counter()
    layouts = []
    hits = []
    for arm,(i,j) in enumerate(PAIRS):
        x = np.where(np.arange(2048)[:,None]%2,bank[j],bank[i])
        idx = expected(np.random.default_rng([seed,arm]),x,True,True)
        layouts.append(data[2][idx]-12)
        hits.append([(v[:,idx].sum(1)>=2).sum() for v in valid])
    return layouts,np.array(hits),setup,perf_counter()-start


def trial():
    for seed in range(314000,314064):
        layouts,hits,setup,search = train(seed)
        scores = [sum(v for j,v in enumerate(row) if j not in PAIRS[i]) for i,row in enumerate(hits)]
        best = np.argmax(scores)
        for i,z in enumerate(layouts):
            yield [seed,i,int(i==best),','.join(map(str,z)),scores[i],*hits[i],
                   risks(z,TEST).mean(),setup,search]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed pair selected offsets score h0 h1 h2 h3 h4 h5 h6 h7 mae setup_s search_s'.split())
        out.writerows(trial())
