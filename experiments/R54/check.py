from itertools import product
from run import history,defaultdict

for cap in range(1,9):
    for threshold in (1,2,9):
        counts = defaultdict(int)
        for path in product((-1,0,1),repeat=cap):
            lead = mixed = 0
            for depth,v in enumerate(path,1):
                lead += v
                mixed += abs(v)
                if abs(lead)>=threshold:
                    break
            counts[depth,mixed,lead] += 1
        assert counts=={k:v*3**(cap-k[0]) for k,v in history(cap,threshold).items()}
