import sys
import csv
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R16.run import trial, np, simulate


def decay(x,steps):
    return simulate(x,steps=steps,correction=lambda d:d/(1+d*d))


spring = ('spring',1,None,'spring',.94*np.array([1,.2,.2]))

if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed index kind scale loss chosen score raw bad_scenes search_s audit_s'.split())
        for seed in range(1700,1724):
            out.writerows(trial(seed,decay,[spring]))
