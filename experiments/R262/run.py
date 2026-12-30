import csv
import sys
from pathlib import Path
from itertools import combinations,permutations,product
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R256.run import graph


def design():
    graphs = sorted(set(map(graph,permutations(range(6)))))
    pairs = list(combinations(range(6),2))
    sig = []
    for g in graphs:
        adj = np.zeros((6,6),int)
        for i,j in g:
            adj[i,j] = adj[j,i] = 1
        distance = 2*adj+adj@adj
        sig.append([distance[i,j] for i,j in pairs])
    return np.array(sig),graphs.index(graph(range(6))),np.array(pairs).T


def trial():
    sig,true,(i,j) = design()
    old = Path(__file__).resolve().parents[1]/'R261/ambiguity.csv'
    with open(old) as f:
        ref = {r['sensor']:int(r['pairs']) for r in csv.DictReader(f)}
    choices = np.array(sorted(product(range(2),repeat=6),key=sum))
    for s in choices:
        name = 's'+''.join(map(str,s))
        visible = (s[i]==s[j]) | choices[:,i] | choices[:,j]
        keys = (visible*3**np.arange(15))@sig.T
        unique = (np.diff(np.sort(keys,axis=1),axis=1)>0).all(1)
        size = (keys==keys[:,true,None]).sum(1)
        assert size[0]==ref[name]
        cover = visible[:,sig[true]==2].all(1)
        for u,(ok,n,all_edges) in enumerate(zip(unique,size,cover)):
            yield [name,'u'+''.join(map(str,choices[u])),choices[u].sum(),int(ok),n,int(all_edges)]


if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('sensor upgrade cost universal size cover'.split())
        out.writerows(trial())
