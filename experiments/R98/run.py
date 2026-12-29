import sys
import csv
from pathlib import Path
from time import perf_counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R92.run import histories,mechanisms,source,np
from R94.run import beta_law
from R97.run import normalized,plan,key


def distribution(b,n):
    ind,common = mechanisms(b,4)
    law = np.column_stack([.75*ind+.25*common,beta_law(b)])
    ids,mult = histories(len(law),n)
    v = law[ids].prod(1)*mult[:,None]
    np.testing.assert_allclose(v.sum(0),1,rtol=0,atol=1e-10)
    return ids,v


def risk(w,v):
    low = w[:,::2]@v[:,::2].T
    high = w[:,1::2]@v[:,1::2].T
    return .45**2*(low*high/(low+high)).sum(1)


if __name__=='__main__':
    start = perf_counter()
    ids,p = distribution(4,4)
    w = normalized(p)
    mass = p.mean(1)
    four = risk(w,distribution(4,6)[1])
    eight = risk(w,distribution(8,3)[1])
    elapsed = perf_counter()-start
    direct = risk(np.full((1,4),.25),distribution(4,10)[1])[0]
    assert abs(direct-mass@four)<1e-10
    bank = plan(9799)
    row = source()
    scale = row['target']/row['variance']
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('a b c d mass mix_low mix_high beta_low beta_high four eight bank_four scale integration_s'.split())
        for i,x in enumerate(w):
            out.writerow([*ids[i],mass[i],*x,four[i],eight[i],int(bank[key(x)]),scale,elapsed])
