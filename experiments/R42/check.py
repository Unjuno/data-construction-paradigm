from run import outcomes,np,targets,SENSOR

assert SENSOR==65534
t = targets()['terminal']
draws = outcomes(np.random.default_rng(424242),np.arange(32),100000)
z = (draws.mean(0)-t)/np.sqrt(t*(1-t)/len(draws))
print('max absolute frequency z',abs(z).max())
assert abs(z).max()<5
