import sys
import csv
from pathlib import Path
from time import perf_counter
from scipy.special import entr
root = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root))
from R138.run import np,population,references,evaluate
from R118.run import histogram


def info(m):
    entropy = entr(m.mean(0)).sum()/np.log(2)
    mi = entropy-entr(m).sum()/len(m)/np.log(2)
    return entropy,mi


def analyze_pair(laws,t,d,n,y,counts,mult):
    prob = laws@np.eye(4)[2*t+d]
    full = mult[None,:]*np.prod(prob[:,None,:]**counts[None,:,:],axis=2)
    np.testing.assert_allclose(full.sum(1),1,atol=1e-12,rtol=0)
    idx = (n+1)*(counts[:,2]+counts[:,3])+counts[:,1]+counts[:,3]
    marg = np.array([np.bincount(idx,weights=w,minlength=(n+1)**2) for w in full])
    risks = []
    means = []
    for m in (marg,full):
        mass = m.sum(0)
        means.append(np.divide(m.T@y,mass[:,None],out=np.zeros((len(mass),2)),where=mass[:,None]>0))
        risks.append(evaluate(m,y)[0])
    gain = mass@np.square(means[0][idx]-means[1]).sum(1)/36
    assert abs(risks[0]-risks[1]-gain)<1e-12
    a,b = info(marg)
    c,e = info(full)
    assert e-b>=-1e-12
    return *risks,gain,a,c,b,e,e-b


def trial():
    ref = np.genfromtxt(root/'R138/information.csv',delimiter=',',names=True,dtype=None,encoding='utf8')
    laws = population(32)
    y = references(32).transpose(0,2,1).reshape(18,2)
    counts,mult = histogram(16,4)
    with open(root/'R137/joint.csv') as file:
        for row in csv.DictReader(file):
            if row['arm']!='joint':
                continue
            seed = int(row['seed'])
            t = np.array(list(row['T']),int)
            for name,col in [('joint','D'),('time','T'),('random','R')]:
                start = perf_counter()
                d = np.array(list(row[col]),int)
                result = analyze_pair(laws,t,d,16,y,counts,mult)
                inv = analyze_pair(laws,1-t,d,16,y,counts,mult)
                np.testing.assert_allclose(result,inv,atol=1e-11,rtol=0)
                old, = ref[(ref['seed']==seed)&(ref['arm']==name)&(ref['views']==16)]
                assert abs(old['bayes']-result[0])<1e-12
                yield seed,name,*result,perf_counter()-start


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed arm marginal full gain H_marg H_full I_marg I_full I_extra seconds'.split())
        out.writerows(trial())
