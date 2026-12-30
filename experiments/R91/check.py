from run import law,estimate,np,Path
old = np.genfromtxt(Path(__file__).parents[1]/'R88/resets.csv',delimiter=',',names=True,dtype=None,encoding='utf8')
for row in old[old['mechanism']=='paired']:
    n = int(row['episodes'])
    assert abs(np.log(estimate(law(2,16),n,.001)/row['variance']))<=n*.001/4+1e-12
