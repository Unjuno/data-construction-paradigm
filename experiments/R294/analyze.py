from run import mp,csv,sys
with open(sys.argv[1]) as f:
    for r in csv.DictReader(f):
        print(*(round(float(x),7) for x in r.values()))
print('KL bound',float(108*mp.log(2)**2))
print('gap bound',float(.75*(1-1/mp.sqrt(8)-mp.exp(-mp.sqrt(8)))))
print('risk bound',float(.43*(1-mp.sqrt(mp.mpf(54)/256))/2))
