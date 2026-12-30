import csv
import sys
from fractions import Fraction as F
from itertools import product
from math import prod

P = (F(1,4),F(1,2),F(1,4))
A = ((F(1,4),F(1,2)),(F(3,4),F(1,2)))
B = ((F(0),F(1,8)),(F(1,2),F(3,4)),(F(1),F(1,8)))


def moment(law,d):
    return sum(w*q**d for q,w in law)


def probability(path,law):
    return P[path[0]]*sum(w*prod(q*(i==j)+(1-q)*P[j]
        for i,j in zip(path,path[1:])) for q,w in law)


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow(['path','A','B'])
        for n in range(1,6):
            for x in product(range(3),repeat=n):
                out.writerow([''.join(map(str,x)),probability(x,A),probability(x,B)])
