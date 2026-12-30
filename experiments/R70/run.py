import csv
import sys
from pathlib import Path
from time import perf_counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from R68.run import trial

if __name__=='__main__':
    with open(sys.argv[1],'x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('depth transitions drift persistent_order redraw_order mixed_order known unknown seconds'.split())
        for d in range(33):
            start = perf_counter()
            results = trial(32,8192,d)
            out.writerow([d,2*(8192-d),*results,perf_counter()-start])
