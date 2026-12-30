## Clock mismatch control
H. Holding the target clock fixed during eight-step search increases long-time MAE by >.001 compared with matching expected activations.
T. 32 paired searches with 512 source queries each, 512 independent test queries per search. R433 arms and streams [43401/43402,2*rep+batch,i]. Direct eight-step propagation with activation .25 or 2^-31. Compute nonreturn mass from off-diagonal states to avoid cancellation. Verify slow score scaled by eight times activation against rate MAE within 1e-7. Evaluate frozen winners by R430 decoder. Record selection frequencies and target MAE.
D. Paired t interval at 95% over 32 independent search mean differences slow minus matched above .001 PASS, below FAIL otherwise UNCERTAIN.
C. Exact short labels give slow search unusually high precision. Rare-event samples would supply still less information. The matched arm assumes accelerated simulation.
U. Same parameter distribution, supplied family and clock. No proof about different processes.
