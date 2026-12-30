from run import sys,csv,F
with open(sys.argv[1]) as f:
    for row in list(csv.reader(f))[1:]:
        s,a,b,c,d,e,g,h,i,j,k,l = map(F,row)
        print(s,a-e,b-g,c-h,j,float(d),float(i),float(k),float(l))
