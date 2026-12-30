import csv
import sys
from pathlib import Path
from time import perf_counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R98.run import np,distribution,normalized,risk,source


def trial():
    start = perf_counter()
    ids,p = distribution(4,4)
    candidates = [distribution(b,24//b)[1] for b in (4,8)]
    row = source()
    scale = row['target']/row['variance']
    old = np.genfromtxt(Path(__file__).parents[1]/'R98/prefixes.csv',delimiter=',',names=True)
    for accuracy in (.5,.6,.75,.9,.95,1.):
        for signal in (0,1):
            prior = np.where(np.arange(4)//2==signal,accuracy,1-accuracy)/2
            np.testing.assert_allclose(prior.reshape(2,2).sum(0),.5,atol=1e-12)
            mass = p@prior
            assert abs(mass.sum()-1)<1e-10
            posterior = normalized(p*prior)
            four,eight = [risk(posterior,v) for v in candidates]
            if accuracy==.5:
                np.testing.assert_allclose([mass,four,eight],[old['mass'],old['four'],old['eight']],rtol=0,atol=1e-10)
            elapsed = perf_counter()-start
            for i in range(len(p)):
                yield [accuracy,signal,i,mass[i]/2,scale*four[i],scale*eight[i],int(four[i]<=eight[i]),elapsed]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('accuracy beta_signal prefix joint_mass four eight choose_four cumulative_s'.split())
        out.writerows(trial())
