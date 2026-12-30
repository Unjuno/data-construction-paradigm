import sys
from pathlib import Path
import numpy as np
from scipy.stats import sem
a = np.genfromtxt(sys.argv[1],names=True,delimiter=',').reshape(2,2,4,4)
assert (a['schedule']==np.arange(4)).all()
risk = a['mae'].mean((0,1))
baseline = a['independent'].mean()
print(risk,baseline,baseline-risk[:,2])
b = np.genfromtxt(Path(__file__).resolve().parents[1]/'R422/paired.csv',
                  names=True,delimiter=',').reshape(1024,2,2,2)
assert np.isin(b['mask'],[85,170]).all()
for j,key in enumerate(('repeated','complement','independent')):
    v = abs(b[key]-b['truth']).mean((2,3))
    expected = risk[:2,j] if j<2 else baseline
    z = (v.mean(0)-expected)/sem(v)
    print(key,z)
    assert (abs(z)<5).all()
