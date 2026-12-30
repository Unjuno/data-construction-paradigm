from run import csv,sys,F
with open(sys.argv[1]) as f:
    for row in list(csv.reader(f))[1:]:
        r,s,c,f,i,t,o = map(F,row)
        print(r,s,float(c),float(f),float(i),float(t),float(o),float(t-i))
