from run import np,sys,SIZES,draw,evaluate
from scipy.stats import t
a = np.genfromtxt(sys.argv[1],delimiter=',',names=True,dtype=None,encoding='utf8').reshape(3,2,64)
assert (a['seed']==np.arange(22300,22364)).all()
assert (a['n']==np.array(SIZES)[:,None,None]).all()
assert (a['rho']==np.array([.35,.85])[:,None]).all()
assert (a['code'][:,0]==a['code'][:,1]).all()
for row in a[:,0,0]:
    scores = evaluate(np.eye(4)[draw(np.random.default_rng(22300),128)],12,.6,row['n'])
    assert scores.argmax()==row['idx']
    np.testing.assert_allclose(scores.max(),row['tv'])
y = a['accuracy']
print(y.mean(2),a['search_s'][:,0,0],a['elapsed_s'].max())
print((a['idx'][1,0]==a['idx'][2,0]).sum())
for d in [(y[2]-y[1]).mean(0),*(y[2]-y[1])]:
    print(d.mean(),*t.interval(.95,63,loc=d.mean(),scale=d.std(ddof=1)/8),sum(d<0))
