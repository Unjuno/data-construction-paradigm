import csv
import sys
from fractions import Fraction as F
with open(sys.argv[1]) as f:
    for r in csv.DictReader(f):
        print(r['L'],r['tv'],r['risk'],r['flag_risk'])
# e > 8/3, and L^2 / 2^L decreases for integer L >= 3.
bound = F(3,8)*F(5,8)*(1-F(24**2,2**24))
print(bound,float(bound))
assert bound>F(23,100)
