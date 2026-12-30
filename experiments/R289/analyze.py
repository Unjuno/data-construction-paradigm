from run import csv,sys,F
with open(sys.argv[1]) as f:
    data = {(int(k),int(s)):list(map(F,v)) for k,s,*v in list(csv.reader(f))[1:]}
for k in (4,8,16,32,64):
    a,b,c = (data[k,s] for s in (-1,0,1))
    lower,upper = (c[2]-a[3])/2,(c[3]-a[2])/2
    print(k,'change gap',float((a[0]-c[1])*3/4),'risk',float(lower),float(upper),
          'nominal errors',float(b[2]-a[2]),float(c[2]-b[2]))
    if k==32:
        assert lower>F(1,10)
