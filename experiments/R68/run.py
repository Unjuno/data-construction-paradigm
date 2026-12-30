import csv
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R53.run import np,binom,components
from R67.run import likelihood,info,ERRORS

GRIDS = [ERRORS,np.array([ERRORS.mean()]),np.r_[ERRORS,np.repeat(ERRORS.mean(),len(ERRORS))]]


def uncertainty(h,grid):
    a = binom.pmf(np.arange(h+1)[:,None],h,grid).mean(1)
    b = a[::-1]
    return .5*(a*b/(a+b)).sum()


def trial(L,B,d):
    parts = components(L,B,d,False)
    drift = sum(base for _,base,_ in parts)
    order = [sum(scale*uncertainty(h,g) for h,_,scale in parts) for g in GRIDS]
    return [drift,*order,drift+np.mean(order[:2]),drift+order[2]]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('depth transitions drift persistent_order redraw_order mixed_order known unknown mechanism_bits residual'.split())
        for d in (0,2,4,8,16,32):
            m = likelihood(d)[2]
            out.writerow([d,2*(8192-d),*trial(32,8192,d),info(m),abs(m.sum(0)-1).max()])
