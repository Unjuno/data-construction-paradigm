from run import csv,sys
with open(sys.argv[1]) as f:
    for row in list(csv.reader(f))[1:]:
        print(*(round(float(x),6) if x else '-' for x in row))
