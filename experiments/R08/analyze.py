import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from R06.analyze import read, ci

m = read(sys.argv[1])
for k,a in m.items():
    assert len(a)==24
    print(k,ci(a))
print('primary',ci(m['orthogonal','velocity',64]-m['kinetic','velocity',64]))
