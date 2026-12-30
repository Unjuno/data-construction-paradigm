import csv
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R431.run import np,sample,decode,split,target


def trial():
    h = 1e-5
    for batch in range(32):
        r,p,active,two,slots = sample(432,batch)
        truth = split(r,p)
        params = [truth,split(active.mean((1,2)),.5)]
        clips = []
        for k in (4,8,12):
            rate = (active&(slots<k)).sum((1,2))/(4*k)
            for j,event in enumerate((active&~two,two)):
                mass = (event&(slots>=k)).sum((1,2))/(64-4*k)
                clips.append(mass>rate)
                known = np.minimum(rate,mass)
                params.append(np.column_stack([known,rate-known])[:,::1-2*j])
        for direction in ([0,h],[h,0]):
            params.extend([truth+direction,truth-direction])
        y = decode(params)
        assert abs(y[0,0]-target(r[0],p[0]))<1e-12
        errors = abs(y[:,1:8]-y[:,:1])
        sensitivity = abs(y[:,8::2]-y[:,9::2])/(2*h)
        for i,row in enumerate(np.column_stack([errors,*clips,sensitivity])):
            yield batch,i,*row


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('batch path pure one16 two16 one32 two32 one48 two48 c1 c2 c3 c4 c5 c6 fixed1 fixed2'.split())
        out.writerows(trial())
