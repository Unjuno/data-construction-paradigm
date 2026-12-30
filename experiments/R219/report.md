## Strength factorization — PASS
Cloud CPU NumPy/SciPy. OPENBLAS_NUM_THREADS=1 python run.py fresh.csv then python analyze.py fresh.csv. Independent matrix-power enumeration 2.92 s including template construction. Max absolute residual 6.58e−17 over 202 cells. R218 exact codes matched 32/32.

### Derivation
Condition on local law and drift. Let P have stationary rows, D=I−P and define F(X,Y) as the ordered triple vector with entries a_i X_ij Y_jk. For schedule gaps g,h put x=r^g, y=r^h. The conditional triple vector is

    z = F(P,P) + x U + y V + xy W
    U = F(D,P), V = F(P,D), W = F(D,D).

Two independent views given this same schedule give zzᵀ. Reversing the schedule interchanges x,y. Terms involving only powers of one coordinate cancel after averaging because both marginal gap distributions coincide. Symmetric terms cancel as well. What remains is

    E_A[x²y−xy²] ((U−V)Wᵀ + W(U−V)ᵀ).

For uniform cyclic pairs (1,2),(2,3),(3,1), the coefficient is
(r−r²)(r−r³)(r²−r³)/3 = r⁴(1−r)³(1+r)/3.
The global law contributes zero. Averaging local matrices over drift and multiplying by the local prior 1/2 gives the template in run.py.

Thus at fixed scale every map M has compressed pair TV proportional to the same nonnegative factor via Mᵀ K M. All strictly interior strengths preserve rankings. At endpoints all codes tie. The log derivative has numerator 4−2r−8r² over r(1−r²), giving a unique interior maximum (sqrt(33)−1)/8 ≈ .593070. Strength .6 reaches .999280 of that maximum. R218 mixed-to-single ratio .455496 agrees with prediction.

Self-audit. This explains identical population rankings and attenuated signal, not the magnitude of empirical search loss. Fixed priors, shared schedule, and two views are essential to this derivation. Changing scale from 12 to 32 leaves relative Frobenius residual .007106 after best scalar alignment. Test three views, where products contain additional powers.
