import sys
import csv
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R46.run import observe,metrics,targets


def trial():
    t = targets()['terminal']
    for cents in range(301):
        m,l = (51200//(base+cents) for base in (200,300))
        cost = m*(200+cents)+l*(300+cents)
        assert cost<=102400
        yield cents,m,l,cost/100,*metrics(observe('joint',m,l),t)


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('cents m l cost mse law_bits zero residual'.split())
        out.writerows(trial())
