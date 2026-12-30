import sys
import numpy as np
a = np.genfromtxt(sys.argv[1],delimiter=',',names=True).reshape(3,2,13)
for row in a.reshape(6,13):
    winner = row[row['tv'].argmax()]
    print(winner['n'],winner['flag'],winner['k'],winner['risk'],row['risk'][4])
print(a['score_s'].sum(),a['audit_s'].sum())
