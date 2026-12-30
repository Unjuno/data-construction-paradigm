from run import F,csv,sys
with open(sys.argv[1]) as f:
    for row in list(csv.reader(f))[1:]:
        r,a,b,c,d,e = map(F,row)
        print(r,a-c,b-d,b-e,float(b),float(e))
