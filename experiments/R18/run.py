import csv
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R17.run import trial, simulate, decay, spring

if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('law seed index kind scale loss chosen score raw bad_scenes search_s audit_s'.split())
        for seed in range(1800,1832):
            for law in (simulate,decay):
                out.writerows([[law.__name__,*row] for row in trial(seed,law,[spring])])
