import sys
import csv
from time import perf_counter
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R317.run import train,validate,rank,panel,calibration,audit,SHIFTS,evaluate,TEST,score,np


def trial():
    for seed in range(318000,318064):
        start = perf_counter()
        layouts,_,_,_ = train(seed)
        best = rank(validate(layouts,panel(seed+1000000,512),(1,3,5,7)))[1]
        cost = perf_counter()-start
        reference = np.arange(8)
        ref_moves,silent = calibration(seed,reference)
        for arm,z in enumerate((layouts[best],layouts[0],reference)):
            start = perf_counter()
            moves,missing = calibration(seed,z)
            cal = perf_counter()-start
            np.testing.assert_array_equal(silent,missing)
            assert np.all(abs((moves+z.mean()-ref_moves-reference.mean())[~silent])<=1)
            base = evaluate(z)
            for j,n in enumerate((1,4,16)):
                delta = SHIFTS+moves[:,:,j]
                pred = audit(z,delta)
                if seed==318000:
                    np.testing.assert_allclose(pred,[[score(z,s,d) for d in ds]
                                            for s,ds in zip(TEST,delta)],atol=1e-14)
                same = (np.sort(z)+moves[:,:,j,None]==reference+ref_moves[:,:,j,None]).all(2)
                yield [seed,arm,n,int(np.ptp(z)==7),same.mean(),base[:,:6].mean(),
                       base[:,6:].mean(),pred[:,:6].mean(),pred[:,6:].mean(),cost,cal]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed arm n contiguous identical base_outer base_inner outer inner search_s cal_s'.split())
        out.writerows(trial())
