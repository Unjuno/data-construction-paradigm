import csv
import sys
from pathlib import Path
from time import perf_counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R314.run import np,train,panel,PAIRS,BANK,TEST,risks


def validate(layouts,val,shifts):
    rel,detect,_ = val
    idx = np.arange(24)[None,:]+np.repeat(shifts,512//len(shifts))[:,None]
    panels = np.stack([np.take_along_axis(np.isin(rel,s)&detect,idx,axis=1) for s in BANK])
    return np.stack([(panels[:,:,z+12].sum(2)>=2).sum(1) for z in layouts])


def rank(hits):
    exclude = hits.copy()
    exclude[np.arange(len(PAIRS))[:,None],np.array(PAIRS)] = 0
    return [exclude.sum(1).argmax(),hits.sum(1).argmax()]


def trial():
    for seed in range(315000,315064):
        layouts,hits,setup,search = train(seed)
        val = panel(seed+1000000,512)
        np.testing.assert_array_equal(hits,validate(layouts,val,(0,8)))
        start = perf_counter()
        odd = validate(layouts,val,(1,3,5,7))
        choices = rank(hits)+rank(odd)
        extra = perf_counter()-start
        x = np.array([risks(z,TEST).mean() for z in layouts])
        yield [seed,*choices,*x[choices],x.mean(),x[0],x.min(),setup,search,extra]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed i0 i1 i2 i3 original all odd both uniform fixed oracle setup_s search_s extra_s'.split())
        out.writerows(trial())
