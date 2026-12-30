from run import csv,sys,F
with open(sys.argv[1]) as f:
    for r in list(csv.reader(f))[1:]:
        if r[0]=='12':
            print(r[1],r[2],*[float(F(x)) for x in r[3:]])
