from run import csv,sys,F
with open(sys.argv[1]) as f:
    for row in list(csv.reader(f))[1:]:
        r,root,cost,v,e,m,x,b = map(F,row)
        print(r,root,float(cost),float(v),float(v-max(e,m,x)),float(v-b))
