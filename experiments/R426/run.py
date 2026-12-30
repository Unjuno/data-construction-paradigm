import sys
import csv
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R424.run import panel,MODES,np,target
from R425.run import risks


def validate():
    for rate in (.05,.10):
        transition = (1-rate)*np.eye(4)+rate/4
        law = np.eye(4)
        for i in range(128):
            assert np.allclose(law,.25+(np.eye(4)-.25)*(1-rate)**i,
                               atol=1e-13,rtol=0)
            law = law@transition


def trial():
    validate()
    aligned,orthogonal,single,double = risks()
    for seed in range(4260000,4264096):
        rng = np.random.default_rng(seed)
        change = panel(rng)[0]
        order = rng.permutation(4)
        scores = ((MODES@(2*change-1))**2).sum(2)
        choice = order[scores[:,order].argmin(1)]
        rate = (choice==np.arange(4)).mean()
        adaptive = orthogonal+rate*(aligned-orthogonal)
        yield seed,rate,aligned,orthogonal,single,double,adaptive


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed rate aligned orthogonal single double adaptive'.split())
        out.writerows(trial())
