import csv
import sys
from time import perf_counter
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R431.run import np,sample,decode,split,target
from R430.run import E,J,K

ARMS = [(k,j) for k in range(1,16) for j in (1,2)]+[(16,0)]


def estimate(data,arm):
    _,_,active,two,slots = data
    k,j = arm
    rate = (active&(slots<k)).sum((1,2))/(4*k)
    if j==0:
        return split(rate,.5)
    indicator = two if j==2 else active&~two
    mass = (indicator&(slots>=k)).sum((1,2))/(64-4*k)
    known = np.minimum(rate,mass)
    return np.column_stack([known,rate-known]) if j==1 else np.column_stack([rate-known,known])


def short(params):
    a,b = params.T
    mat = E+.25*(a[:,None,None]*(J-E)+b[:,None,None]*(K-E))
    v = np.tile(E[0],(len(a),1,1))
    for _ in range(8):
        v = v@mat
    return v[:,0,0]


def search():
    losses = []
    for batch in range(8):
        data = sample(43301,batch)
        truth = short(split(*data[:2]))
        losses.append([abs(short(estimate(data,arm))-truth).mean() for arm in ARMS])
    return np.mean(losses,axis=0)


def trial():
    start = perf_counter()
    losses = search()
    best = ARMS[losses.argmin()]
    print('search',best,perf_counter()-start)
    for i,value in enumerate(losses):
        yield 0,i,*ARMS[i],value,0,0,0
    start = perf_counter()
    for batch in range(32):
        data = sample(43302,batch)
        r,p,active,two,_ = data
        full = np.column_stack([(active&~two).mean((1,2)),two.mean((1,2))])
        arms = [best,(16,0),(8,1)]
        y = decode([split(r,p),*[estimate(data,arm) for arm in arms],full])
        assert abs(y[0,0]-target(r[0],p[0]))<1e-12
        for i,row in enumerate(abs(y[:,1:]-y[:,:1])):
            yield 1,256*batch+i,*best,*row
    print('test',perf_counter()-start)


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('test index k type loss pure manual full'.split())
        out.writerows(trial())
