from run import csv,sys,mp
with open(sys.argv[1]) as f:
    for row in list(csv.reader(f))[1:]:
        print(*(round(float(x),8) if x else '-' for x in row))
print(3*mp.log(2)**2*6**4/64)
print(.75*(mp.exp(-1/(mp.mpf('1.69')-mp.power(2,-32)))-mp.exp(-mp.mpf('1.69'))))
