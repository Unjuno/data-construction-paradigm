from run import *
from R140.run import learn,np
import csv
with open(Path(__file__).parents[1]/'R140/cells.csv') as f:
    for row,(_,name,t,d,*_) in zip(csv.DictReader(f),learn(14000)):
        assert name==row['arm']
        np.testing.assert_array_equal(t,np.array(list(row['T']),int))
        np.testing.assert_array_equal(d,np.array(list(row['D']),int))
