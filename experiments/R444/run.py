import sys
import csv
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R443.run import np,worlds,ratio,factors,combine,evaluate

AMPS = [(.12,0),(0,.12),(.12,.12),(0,0)]


def fits(f,order):
    r,p = 1-f[:,:,0],ratio(f)
    x,z = factors(f,order)
    assert np.allclose(combine(r,p),f)
    return combine(x,p),combine(r,z),combine(x,z)


def trial():
    for b in range(16):
        for a,c,truth,f,order in worlds(444,b,AMPS):
            y = evaluate(truth,f,*fits(f,order),*fits(truth,order))
            for i,row in enumerate(y):
                yield b,i,a,c,*row


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('batch path a c truth rows rate jump both limR limJ limB'.split())
        out.writerows(trial())
