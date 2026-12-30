import sys
import csv
from pathlib import Path
from fractions import Fraction as F
root = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root))
from R392.run import np,scan,BLOCK,TRUE,DEN,orbit,layouts
from R388.run import scan as parity
from R376.run import refines
from R382.run import R


def policy():
    with open(root/'R378/audit.csv') as f:
        candidates = [(F(r['brier']),tuple(map(int,r['code'].split('.')))) for r in csv.DictReader(f)
                      if all(r['loss'+k]=='0' for k in '134') and int(r['size'])<=6]
    parent = min((risk,c) for risk,c in candidates if len(c)<=5)[1]
    return min((risk,c) for risk,c in candidates if refines(c,parent))[1]


def trial():
    codes = {'nested':policy(),'full':tuple(1<<i for i in range(7))}
    for h in range(18):
        values = scan(h)[3] if h<17 else parity()[4]
        for name,code in codes.items():
            for m in code:
                mass = BLOCK[m]
                avg = mass@R
                raw = mass@values
                win = avg==avg.max()
                phase = 0
                for o in np.unique(orbit[win]):
                    idx = orbit==o
                    assert win[idx].all()
                    assert int(raw[idx].sum())==int(avg[idx][0])*16*int(idx.sum())
                    phase += int(raw[idx].max())*int(idx.sum())
                best = int(raw.max())
                chosen = int(raw[win].max())
                assert best>=chosen>=F(phase,int(win.sum()))>=16*int(avg.max())
                yield [h,name,m,best,chosen,16*int(avg.max()),F(phase,int(win.sum())),
                       layouts[raw.argmax()],layouts[np.flatnonzero(win & (raw==chosen))[0]],16*DEN]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('h code mask best lex averaged phase best_layout lex_layout denominator'.split())
        out.writerows(trial())
