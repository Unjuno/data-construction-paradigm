from run import csv,sys,F
with open(sys.argv[1]) as f:
    for row in list(csv.reader(f))[1:]:
        r,n,c,v,g,f,o,b = map(F,row)
        print(r,n,float(c),float(v),float(v-g),float(v-f),float(v-o),float(v-b))
