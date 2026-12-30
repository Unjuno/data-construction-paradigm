## Shared negative evidence
H. Sharing narrow scans across code symbols at 448 wide and 64 narrow improves MAE by >.001 over separate estimation and beats separate balanced training.
T. 256 fresh policies seeds 411000–411255. R410 budget grid and nested sampling with streams [411,seed,1/2]. Pool all narrow scan counts without changing wide estimates. Compare shared and separate, check wide-only equality. Verify true narrow distribution independent of group. Record miss and false alarm.
D. Bonferroni 97.5% paired t intervals on separate 64 minus pooled 64 and separate 256 minus pooled 64 above .001 and zero PASS, either upper below FAIL else UNCERTAIN.
C. Pooling uses prior structural knowledge. If narrow geometry depends on gap, sharing could be harmful. Check such a violation next.
U. Fixed total scans, conditional full-information evaluator. Known time law and simulated labels.
