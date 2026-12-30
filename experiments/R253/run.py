import csv
import sys
from pathlib import Path
from itertools import product
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R252.run import A,B,P,F,probability


def pair(x,y,law):
    return sum(w*probability(x,((q,F(1)),))*probability(y,((q,F(1)),)) for q,w in law)


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('path sharedA sharedB independentA independentB longA longB'.split())
        for z in product(range(3),repeat=6):
            x,y = z[:3],z[3:]
            out.writerow([''.join(map(str,z)),*[pair(x,y,l) for l in (A,B)],
                          *[probability(x,l)*probability(y,l) for l in (A,B)],
                          *[probability(z[:5],l)*P[z[-1]] for l in (A,B)]])
