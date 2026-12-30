from fractions import Fraction as F
import csv
import sys
with open(sys.argv[1]) as f:
    for r,t,p,e in list(csv.reader(f))[1:]:
        print(r,t,'regret',F(t)-F(p),F(t)-F(e))
