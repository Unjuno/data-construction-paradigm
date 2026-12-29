from run import np,pooled,channel,small,designs,assess,world
import csv
from pathlib import Path

with open(Path(__file__).parents[1]/'R26/phase.csv') as f:
    ref = {(int(r['n']),int(r['b'])):float(r['hidden']) for r in csv.DictReader(f)
           if r['mode']=='four'}
x = np.array([0,.001,.1,.3])
np.testing.assert_allclose(pooled(x,x,23,51),channel(x,74,'four'),atol=1e-12)
np.testing.assert_allclose(pooled(x,x[::-1],23,51),pooled(x[::-1],x,51,23),atol=1e-12)
for n in (16,64,256,1024):
    for b in (2,4,8,16):
        for key,c,m in designs(n,b):
            err,known,res = assess(m,world(n)[1])
            assert known<=err+1e-12 and res<1e-9
            if key=='original':
                assert abs(err-ref[n,b])<1e-12
            if key=='shift':
                assert np.all(m.reshape(4,4,32)[1:,1:,8:16]==0)
                assert np.all(m.reshape(4,4,32)[1:,1:,24:]==0)
