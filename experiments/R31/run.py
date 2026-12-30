import sys
import csv
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R30.run import designs,assess,world,np


def entropy(p):
    p = p[p>0]
    return -p@np.log2(p)


def trial(n,b):
    mass, = [m for k,_,m in designs(n,b) if k=='shift']
    x,y = np.indices((4,4)).reshape(2,-1)
    both = ((x>0)&(y>0)).astype(int)
    codes = dict(full=4*x+y,ordered=4*np.minimum(x,y)+np.maximum(x,y),
                 total=x+y,both=both,augmented=2*(x+y)+both)
    for name,code in codes.items():
        labels,idx = np.unique(code,return_inverse=True)
        out = np.zeros((len(labels),32))
        np.add.at(out,idx,mass)
        law = out.reshape(len(labels),2,2,8).mean((1,3))
        h = entropy(law.mean(1))
        mi = h-(entropy(law[:,0])+entropy(law[:,1]))/2
        yield n,b,name,len(labels),h,mi,*assess(out,world(n)[1])


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('n b code occupied entropy law_mi mse known residual'.split())
        for n in (16,64,256,1024):
            for b in (2,4,8,16):
                out.writerows(trial(n,b))
