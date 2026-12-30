import csv
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R416.run import np, E, J, K, batch, truth


def trial():
    seeds = range(417000,418024)
    change,jump = np.stack([np.random.default_rng(s).random((2,4,64)) for s in seeds],axis=1)
    for c in (.05,):
        pair = [.5-c,.5+c]
        ys = list(map(truth,pair))
        for n in (16,64):
            for p,y in zip(pair,ys):
                d = (change[:,:,:n]<.75)*(1+(jump[:,:,:n]<p))
                f = E[d].mean(2)
                assert np.array_equal(d!=0,change[:,:,:n]<.75)
                estimates = []
                for freq in (f,f.mean(1,keepdims=True)):
                    active = sum(freq[:,:,k,None]*mat for k,mat in enumerate((E,J,K)))
                    estimates.append(batch(active))
                margin = (d==2).sum((1,2))-(d==1).sum((1,2))
                guesses = np.choose(1+np.sign(margin),[ys[0],np.mean(ys),ys[1]])
                for seed,raw,pool,guess in zip(seeds,*estimates,guesses):
                    yield seed,c,n,p,y,np.mean(ys),raw,pool,guess


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed contrast n p truth binary raw pool candidate'.split())
        out.writerows(trial())
