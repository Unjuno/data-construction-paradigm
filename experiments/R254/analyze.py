from run import read,F,csv,sys,defaultdict,lcm

groups = defaultdict(list)
with open(sys.argv[1]) as f:
    for r in csv.DictReader(f):
        groups[r['kind']].append((F(r['A']),F(r['B'])))
rows = read()
den = lcm(*(x.denominator for _,a,b in rows for x in (a,b)))
raw = [(int(a*den),int(b*den)) for _,a,b in rows]
check = F(sum(abs(a*c-b*d) for a,b in raw for c,d in raw),2*den**2)
for kind,p in groups.items():
    one = sum(abs(a-b) for a,b in p)/2
    two = sum(abs(a*c-b*d) for a,b in p for c,d in p)/2
    if kind=='full':
        assert two==check
    print(kind,len(p),one,two,float(two))
