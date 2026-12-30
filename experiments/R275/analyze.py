from run import csv,sys,F,defaultdict
data = defaultdict(list)
with open(sys.argv[1]) as f:
    for r,k,p,m,e,j in list(csv.reader(f))[1:]:
        data[r].append((F(p)*int(j),F(m),F(e),max(F(m),F(e))))
for r,v in data.items():
    freq,m,e,a = map(sum,zip(*v))
    print(r,float(freq),float(m),float(e),float(a),float(a-max(m,e)))
