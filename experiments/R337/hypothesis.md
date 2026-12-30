## Transfer of learned orientation to unseen pooling
H. A fine-only direction classifier reduces pooled endpoint MAE by >.001 versus balanced reconstruction.
T. Exploratory R336 replay, 12 paired fits. Per fit generate 1024 independent R328 source panels (N512, odd gaps and shifts) seed 337000+i. Include each and its reflection labeled by orientation. Use 48 ExtraTrees, min leaf 12 on flattened panels only. No singleton or centroid features. Deploy on pooled panels expanded by duplication, map predicted original to right, reflected to left. Check replay of designed direction, compare fixed and R336 rule. Record classification accuracy, setup, fit and inference costs.
D. Fit-level paired 95% t interval for balanced minus learned above .001 PASS, below FAIL, otherwise UNCERTAIN.
C. Absolute position can predict reflection due to the off-center window. Also evaluate a control trained and deployed with each panel rolled to center its median positive column (empty unchanged). No target labels for training.
U. Orientation labels and side mapping are supplied. Target outcomes reused. Classifier does not discover probes or the endpoint law.
