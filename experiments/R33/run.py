import sys
import csv
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R32.run import observations,codes,loss,decoder


def optimal(m,t):
    return loss(m,t,decoder(m,t))


def trial():
    for s in (0,10):
        m,_ = observations(s/100)
        for d in (0,10):
            _,t = observations(d/100)
            for name,a in codes(m):
                known = (optimal(a[:,:8],t[:8])+optimal(a[:,8:],t[8:]))/2
                yield s,d,name,optimal(a,t),known


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('source target code mse known'.split())
        out.writerows(trial())
