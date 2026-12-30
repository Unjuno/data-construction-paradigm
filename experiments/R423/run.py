import sys
import csv
from pathlib import Path
from scipy.stats import binom, hypergeom
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R419.run import np,target

MODES = np.array([[1,1,1,1],[1,-1,1,-1],[1,1,-1,-1],[1,-1,-1,1]])


def counts(h,p):
    result = np.convolve(binom.pmf(np.arange(h+1),h,.95*p),
                         binom.pmf(np.arange(33-h),32-h,.45*p))
    check = [1.]
    for rate in [.95]*h+[.45]*(32-h):
        check = np.convolve(check,[1-rate*p,rate*p])
    assert np.allclose(result,check,atol=1e-14,rtol=0)
    return result


def loss(h,p,gap):
    positive = counts(h,p)
    negative = counts(32-h,1-p)
    margin = np.convolve(positive,negative[::-1])
    wrong = margin[:32] if p>.5 else margin[33:]
    return gap*(wrong.sum()+margin[32]/2)


def trial():
    gap = target(.70,.55)-target(.70,.45)
    assert gap>0
    single = hypergeom.pmf(np.arange(9),16,8,8)
    two = np.convolve(single,single)
    independent = np.convolve(two,two)
    for p in (.45,.55):
        risks = np.array([loss(h,p,gap) for h in range(33)])
        for phase in (-1,1):
            for i,drift in enumerate(MODES):
                for j,schedule in enumerate(MODES):
                    # A matched row contributes k high events to the positive arm.
                    k = np.arange(9)
                    same = (schedule==phase*drift).sum()
                    h = same*k+(4-same)*(8-k)
                    yield p,phase,i,j,single@risks[h],independent@risks


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('p phase drift schedule mae independent'.split())
        out.writerows(trial())
