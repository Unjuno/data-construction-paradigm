## Co-detection span as a routing signal
H. With only 16 panels, a span rule beats dominant16 by >.003 mean MAE.
T. Fresh R319 seeds 322000–322127. If any panel has two detections separated by at least eight positions use dominant, else use single centroid. Eight is the number of query sites. Compare mean, per-gap and silent fallback against R321 validation48 and dominant16. Check span decision against actual gaps for diagnosis only. Include unseen gaps 6,8,10,16 as secondary stress test. Generate all controls from paired observations.
D. Paired seed t interval 95% dominant minus span averaged over gaps 4,12,20 and shifts wholly above .003 PASS, below FAIL else UNCERTAIN.
C. The hand threshold exploits fixed support shape. Adjacent gap changes could make the expected rule brittle. Additional validation could adapt.
U. Known interval width of the measuring schedule. No optimization of the threshold using test data. Extra controls do not enter span routing.
