import sys
import csv
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R45.run import np,world,channels,risk,targets


def events(e=.1):
    p = np.tile(world(1024)[0],4)
    a = np.arange(32)//8
    def probabilities(aligned):
        two = np.where(aligned,(1-e)*p+e*p*p,p*p)
        one = 2*(p-two)
        return np.stack((1-one-two,one,two))
    return probabilities(a==1),probabilities(a==3)


def step(probs,mode):
    s = np.arange(16)
    if mode=='joint':
        one = np.minimum(s//4+1,3)*4+s%4
        two = (s//4)*4+np.minimum(s%4+1,3)
    else:
        assert mode in ('odd','total')
        one = np.minimum(s+1,15)
        two = np.minimum(s+2,15) if mode=='total' else s
    mat = np.zeros((32,16,16))
    for dest,prob in zip((s,one,two),probs):
        mat[:,s,dest] += prob[:,None]
    return mat


def observe(mode,m=256,l=170,e=.1):
    x,y = events(e)
    first = np.linalg.matrix_power(step(x,mode),m)
    second = np.linalg.matrix_power(step(y,mode),l)
    return (first@second)[:,0,:].T


def metrics(mass,t):
    law = mass.reshape(len(mass),2,2,8).mean((1,3))
    def h(x):
        x = x[x>0]
        return -x@np.log2(x)
    info = h(law.mean(1))-(h(law[:,0])+h(law[:,1]))/2
    return risk(mass,t)/t.var(),info,mass[0].mean(),abs(mass.sum(0)-1).max()


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('method mse law_bits zero residual'.split())
        t = targets()['terminal']
        for name,mass in channels():
            if name in ('raw',1):
                out.writerow([name,*metrics(mass,t)])
        for mode in ('odd','total','joint'):
            out.writerow([mode,*metrics(observe(mode),t)])
