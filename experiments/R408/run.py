import csv
import sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R406.run import np,policy,DATA,HITS,HALF,validate,risks


def batch(seed):
    code = policy(np.random.default_rng(seed))
    rows = []
    for d in DATA:
        for j,p,v in DATA[d]:
            for rep in (0,1):
                rng = np.random.default_rng([408,seed,d,j,rep])
                batches = rng.multinomial(128,p.ravel(),size=4).reshape(4,*p.shape)
                score = validate(code,batches,HITS,HALF)
                rows.append([seed,d,j,rep,score,*risks(code,batches,v)])
    return rows


if __name__=='__main__':
    with open(sys.argv[1],'x') as f, ProcessPoolExecutor(3) as pool:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed distance j rep score raw half'.split())
        for rows in pool.map(batch,range(408000,408128)):
            out.writerows(rows)
