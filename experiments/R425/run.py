import sys
import csv
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R424.run import panel,MODES,np,target
from R423.run import hypergeom,counts


def risks():
    gap = target(.70,.55)-target(.70,.45)
    weights = hypergeom.pmf(np.arange(9),16,8,8)
    rows = []
    for p in (.45,.55):
        margins = np.stack([np.convolve(counts(h,p),counts(32-h,1-p)[::-1])
                            for h in range(0,33,4)])
        aligned = weights@margins
        orthogonal = margins[4]
        single = .25*aligned+.75*orthogonal
        double = np.convolve(single,single)
        def error(prob):
            assert abs(prob.sum()-1)<1e-12
            i = len(prob)//2
            wrong = prob[:i] if p>.5 else prob[i+1:]
            return gap*(wrong.sum()+prob[i]/2)
        rows.append(list(map(error,[aligned,orthogonal,single,double])))
    assert np.allclose(rows[0],rows[1])
    result = np.mean(rows,axis=0)
    old = np.genfromtxt(Path(__file__).resolve().parents[1]/'R423/exact.csv',
                        names=True,delimiter=',').reshape(2,2,4,4)
    assert np.allclose(result[:2],old['mae'].mean((0,1))[0,:2],rtol=0,atol=1e-12)
    return result


def trial():
    aligned,orthogonal,single,double = risks()
    for seed in range(4250000,4254096):
        rng = np.random.default_rng(seed)
        change = panel(rng)[0]
        order = rng.permutation(4)
        scores = ((MODES@(2*change-1))**2).sum(2)
        choice = order[scores[:,order].argmin(1)]
        rate = (choice==np.arange(4)).mean()
        adaptive = orthogonal+rate*(aligned-orthogonal)
        yield seed,rate,aligned,orthogonal,single,double,adaptive


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed rate aligned orthogonal single double adaptive'.split())
        out.writerows(trial())
