## Baseline audit at 1d3c345

EXP001/002 check partitions only. EXP003 changes encoding under the same affine target. EXP004 changes the masked targets themselves and permits copying repeated registers. EXP005 loses independent registers, confounding information and provenance. In EXP006 the two history snapshots concatenate to the original state, with period 15 in the archive. EXP007 trains on 1–16 and includes decay already saturated at 16. None isolates transfer to a new sensor.

Recomputed 600-update medians from curves for R01 history/difference (.09928/.07892) and R02 original/winner/manual (.10027/.07842/.07855). R01 linear extrapolation remains a strong control. Regenerated R03 summary.txt, R04 summary.csv and R05 summary.txt and paths.csv in disposable copies with identical contents. R03 transfers coefficients across laws, R04 drag can discard history, R05 dynamic loses 35 vs 8 wins against full fixed with 29 ties. The R05 run.py header still says R04. Branch selection uses validation, with repeated reuse and shared scenes. No historical training rerun.

## R06–08 decisions

Chose a periodic lattice over additional disc transforms to separate propagation from dissipation and permit an exact overlap control. Frozen probes avoid conflating head reuse with representation transfer. Raw ridge intentionally differs in capacity to test linear sufficiency. Chose independent confirmation after exploratory selection, then a distribution-preserving intervention over more seeds on the same comparison. Protocol commits precede results. See each report for checks, counterexamples and limitations.

Next R09 should hold out an entire heat flux family, separate specification-assisted zero-shot from adaptation, compare frozen and full retraining and vary the coupling law. Check whether a direct analytical predictor dominates. Preserve the long-term computational target separately.

## R09–11 decisions
The nonlinear spring tests a boundary of R08. Temperature plus velocity beat temperature alone, motivating a matched-label shuffle. Since the shuffle removes predictability, R11 used an equally structured counterfactual. Each primary contrast passed its own registered criterion. These are sequential questions, with no family-wide significance claim. All three archived CSV files reproduced byte for byte. R09 checks and four core tests passed.

R12 candidate: hold out temperature and flux supervision together. Compare predicted mechanical work and thermal exchange across multiple horizons with a simple physics baseline. Separate externally supplied laws from estimated fields. Track full generation and inference costs before efficiency claims.

## R12–13
Replaced future temperature supervision by a learned local velocity step and specified thermal evolution. Cubic gains led to a scale stress test. Rare failures at 2x and widespread failures at 4x motivate testing bounded nonlinear features before sensor search. Preserve all failure rows. The research goal continues across experiment and session boundaries.

## R14–16
R14 confirmed a strong hand prior and triggered a search with only one-step mechanical observations. R15 had high random-comparator variance, motivating exact within-pool averaging after source-only selection in R16. The human control remained superior. Next change the law and refit from short mechanical observations. This tests portability of the selection rule, not zero-shot prediction of an unknown law.

## R17–19
Separated R17 practical failure from R18 paired directional interaction. For the first computational observation study chose a process with independently verifiable exact labels instead of a hard unknown reference. R19 exposed severe missed events with fixed samples. Next hold the primitive transition budget fixed to distinguish observation construction from sample count.

R20 separates primitive exposure from what is retained. The remaining bit-budget difference motivates a fixed-width comparison using only source counts.

## R21–23
Separating transmitted bits from internal memory exposed clipping as a source of reversal. After optimizing a streaming counter on known conditional distributions, removed rate labels from selection by pairing independent views. Next remove the oracle decoder. Keep the prior and analytic baselines for evaluation only.

R24 showed near-oracle average risk with a law-specific proxy. R25 will examine identifiability when reset one-step observations hide dependence between successive events.

## R25–28
The independent-flip assumption in R24 motivated a law pair indistinguishable from reset observations. Synchronization was a hidden condition for short endpoint success. R27 sensitivity to externally imposed window scaling led to R28. The latter separates limiting risks but leaves finite-size corrections open. All probabilities refer to synthetic switch processes with efficient exact recurrence.

R29 contributions preserved their signs in both orders. Law-specific corrections cannot be deployed. R30 will test paired phase choices without access to the law.

## R30–35
Charging shift cost revealed that splitting helps mainly for short intervals. Coarsening fixed observations isolated a useful joint flag, then imperfect repetition overturned the result. The paired-search failure led to a controlled intervention on what source views share. R35 improved low-redraw risk with identical single-view distributions. Next verify finite-sample selection before extending to new laws or tasks.

R36 replicated the pairing effect with empirical source pairs. For the next transfer matrix, freeze these same codes before testing targets with different dependence on phase.

## R37–40
A useful pairing for one target can suppress signal for another. The asymmetry survived finite readout learning and reversed with exposure. Integrating over calibration revealed that variance within populated codes accounts for most of the excess error of a fine readout at 64 labels. Test learned grouping as an estimator rather than deleting the full code.

R41 motivated removing privileged exact calibration labels. Compare label noise at the same world count, then assess the cost of repeated observations.

## R42–44
Replacing privileged probabilities by realized labels reversed the preferred readout. With expensive inputs repeated outcomes helped. Reducing input duration lowered optimal repeats but left almost no predictive signal with fixed thinning. Next remove avoidable thinning and compare to the full event-count limit at the shortest duration.

R45 isolated thinning from exposure. Over 71% of short raw observations contain no odd endpoints. Next instrument the intermediate state under the same primitive budget.

## R46–48
An intermediate state improved prediction under a fixed transition count, but the gain vanished at unit marginal read cost even after optimizing both allocation grids. To test a different sufficiency boundary, branch to first passage in a walk with hidden drift. This changes the target from endpoint parity to a path-dependent event. The specified enumeration remains exponential with an efficient independent reference.

R49 verifies a path-dependent long observation using independent exact references. The endpoint sufficiency argument requires an order law. Next hold the pair increments fixed and change only hidden ordering.

R50 separates the information needed for first passage from equal endpoint data. The absolute ambiguity shrinks on the size grid. Compare its importance to drift estimation noise before assuming intermediate measurements deserve budget.

## R51–54
A sparse order observation resolved ambiguity, but further observations compete with estimating drift. First-hit stopping worked in the noiseless process and lost at 5% report noise. Waiting for a lead of two restored a small gain in this regime. The posterior readout uses known dynamics. Next test whether short observations can calibrate the observation policy when report accuracy is not supplied.

The R55 search transferred at known deployment noise, but estimates near chance confused fixed eight with zero probing. Remove privileged noise at deployment before attributing practical value to acquisition changes.

## R56–59
Shared error made same-event duplicate calibration unreliable. Reports across independent events with persistent direction support likelihood integration. Empirical calibration on short labeled episodes nearly matched the known-prior result under a shared noise-generating process. Test whether matching marginal noise suffices when its persistence changes.

R60 shifts dependence rather than the report marginal. Test if unlabeled order reports suffice to choose an appropriate readout without long labels.

## R61–65
Extra diagnosis reads required substantial amortization. Passive reuse avoided those reads but depended on stable observation laws. Probabilistic forecasts mitigated the failure at a matched switch rate. Next compare a mixture over time scales at unseen intermediate rates. Distinguish marginal likelihood of source reports from terminal transfer.

R66 weak gains warrant an information audit before any larger filter search. Inspect what identifies the mechanism in a single deployment and what identifies a switching rate across deployments. Do not infer history-level entropy from a mean posterior alone.

R67 distinguishes direction, mechanism and time-scale evidence. Increasing probe depth improved mechanism information but costs endpoint observations. Next compute a matched-budget risk bound under known mechanism before attempting a new learned filter.

## R68–71
The dominant gain at fixed reads came from more reliable direction estimates. Conditional stopping improved on all tested static depths. The threshold chosen from L=4 was optimal on the previously studied sizes, with constant reads per target time step. Hold out a new size and vary the measurement scaling to challenge that linkage.

R72 budget mismatch suggests matching reads per target step across sizes. L=4 lacks the 64 reads needed for the full gate at low relative exposure. Use L=8 as a design source with sufficient support; avoid extrapolating an infeasible policy.

The large R73 contrast was driven by a weak transfer baseline under limited reads. Compare a budget-matched static policy learned from the same source and a no-probe baseline next.

## R74–76
Mandatory probes made the low-budget gate uncompetitive. Unlike the original gate, the revised menu can select no probes. Its advantage survived finite validation at 4096 examples but not conclusively at 256. Remove the privileged short probability labels next. Keep known-model decoding separate from empirical policy selection.

R77 motivates using the observations within the label-generation process while maintaining one independently drawn path per world. Distinguish extra readout and combinatorial integration costs from extra simulation.

[R78](../experiments/R78/report.md) Conditional short labels reduced mixed target risk by 7.245e−6. Family contrast uncertain.

[R79](../experiments/R79/report.md) Empirical bins improved mixed target risk vs binary by 4.164e−6.

[R80](../experiments/R80/report.md) Source hit loss selected the original partition 188/192 times. Order deletion may reverse label and transfer rankings.

[R81](../experiments/R81/report.md) Confirmed opposite label and transfer rankings on average. Lowest budget reverses target effect.

[R82](../experiments/R82/report.md) Matched occupancy preserved the reversal between minimum and higher read budgets.

[R83](../experiments/R83/report.md) Forced zero probes improved risk by 12.044e−6 at L=22 and matched the source population choice.

[R84](../experiments/R84/report.md) Common flips changed mean excess MSE vs zero from −51.751 to +16.319 millionths with frozen decoding.

[R85](../experiments/R85/report.md) 64 trusted short examples improved common-flip risk vs zero by 7.797e−6, with losses on two seeds.

[R86](../experiments/R86/report.md) Unlabeled 32-pair disagreement test had 0.2004e−6 regret with supplied marginal and two known mechanisms.

[R87](../experiments/R87/report.md) Under independent fair orientations, unlabelled common flip rates .05 and .50 are indistinguishable with 29.1802e−6 Bayes gap.

[R88](../experiments/R88/report.md) Independent paired resets reduced regret to 2.2982e−6 at 16 episodes but missed the 1e−6 threshold.

[R89](../experiments/R89/report.md) Four blocks met the threshold at 0.285342e−6. Disjoint comparison regret rose again at 32 vs 16 blocks.

[R90](../experiments/R90/report.md) Full sign counts strictly improve 32 vs 16 blocks under R87 assumptions by a stochastic map. R89 reversal came from compression.

[R91](../experiments/R91/report.md) Source chose 35 resets and met the L=24 gap constraint. Post-lock target minimum in the menu was 21.

[R92](../experiments/R92/report.md) At 25% common-mode calibration failures, excess MSE rose to 7.5562e−6 frozen and 1.5254e−6 supplied.

[R93](../experiments/R93/report.md) Four blocks per episode helped frozen decoding but hurt supplied decoding at fixed total observations.

[R94](../experiments/R94/report.md) Matched pairwise error laws preferred different groupings. Beta favored four, mixture eight.

[R95](../experiments/R95/report.md) Independent raw simulation confirmed opposite allocation rankings with simultaneous intervals excluding zero.

[R96](../experiments/R96/report.md) Hidden-family adaptation lost to fixed four by 0.5204e−6 despite beating fixed eight.

[R97](../experiments/R97/report.md) Adaptive choices tied fixed four in all sampled histories. Registered result UNCERTAIN.

[R98](../experiments/R98/report.md) All 495 reachable R97 prefix types favored four. No switching benefit within this class.

[R99](../experiments/R99/report.md) At .90 signal accuracy adaptive gain over equally informed fixed actions was 0.040238e−6. None at .75.

[R100](../experiments/R100/report.md) Constructed bit accuracy .749605 at 64 auxiliary worlds gave no switching gain despite substantial cost.

[R101](../experiments/R101/report.md) Threshold −1.25 lowered accuracy to .663 but reduced target regret by 4.420e−9 over zero threshold.

[R102](../experiments/R102/report.md) Independent diagnostic histories confirmed accuracy loss .08796 and MSE reduction 3.686e−9 with frozen thresholds.

[R103](../experiments/R103/report.md) Selected vs zero advantage reversed at 2.573% auxiliary family mismatch. At 10% selected lost by 12.757e−9.

[R104](../experiments/R104/report.md) Worst gap fell 6.856e−9 entirely by retuning. No switching or threshold change, with 4096 auxiliary transitions.

[R105](../experiments/R105/report.md) Learned short-hit regression reduced long MSE by .006472 with invertible scaling. Blind slightly beat full.

[R106](../experiments/R106/report.md) Order removal helped at 2048 but hurt at 8192 examples per size. Decay beat blind and permutation.

[R107](../experiments/R107/report.md) Short-hit grid search beat uniform by .003819 but lost to hand scaling by .001405 at L=28.

[R108](../experiments/R108/report.md) Source dispersion estimated exponent .99965 and cut long-horizon MSE by .001746 vs short outcome grid.

[R109](../experiments/R109/report.md) Fixed 256-step budget reversed R108. Dispersion scaling lost to constant by .004399 MSE.

[R110](../experiments/R110/report.md) Split reliability correction beat raw by .003189 MSE at 256 steps and left .000282 excess vs supplied posterior.

[R111](../experiments/R111/report.md) Learned moment exponents −2.005 and .015 met the .0005 noninferiority margin at L=32.

[R112](../experiments/R112/report.md) Same aggregate, different source partition: parity cut MSE by .003393 at half copying. No-copy interval includes zero.

[R113](../experiments/R113/report.md) Unlabeled matching recovered all half-copy edges. Parity minus learned MSE .000906 but MAE reversed descriptively.

[R114](../experiments/R114/report.md) Fixed-layout matching improved MSE but worsened MAE. Changing source layouts reversed its MSE advantage until re-matched.

[R115](../experiments/R115/report.md) Exact aggregate audit retained the MAE reversal. Learned partition predictions were closer to posterior means and farther from medians.

[R116](../experiments/R116/report.md) A 129-point unseen prior preserved the MSE/MAE reversal. Coarse prior support alone was insufficient to explain it.

[R117](../experiments/R117/report.md) Independent two-step resets cannot reveal persistence. Equal-prior ambiguity at L=32 is .016084 even given drift and order.

[R118](../experiments/R118/report.md) Eight four-step equality bits removed 62.35% of isolated-reset ambiguity with drift and order given.

[R119](../experiments/R119/report.md) All 32 paired seeds selected equality, shuffled 0. Registered t decision uncertain for identical outcomes.

[R120](../experiments/R120/report.md) Only 5/32 recovered equality at 256 worlds despite a unique population optimum.

[R121](../experiments/R121/report.md) Eight vs two views per world cut MSE by .002834 at fixed 512 observations.

[R122](../experiments/R122/report.md) Equality within .000267 of best at 64 but gap .004302 at 256. Reflection obscures drift sign.

[R123](../experiments/R123/report.md) Equal split partner 95 beat best single by only .00001867. Even the oracle partner missed .0003.

[R124](../experiments/R124/report.md) At 64 probes source transferred six equality reads vs target optimum 39. Even optimal gain was only .00007534.

[R125](../experiments/R125/report.md) Normalized variance improved over source by .002884 at 64 but lost to half split and reversed at 256.

[R126](../experiments/R126/report.md) Short labels with deployment observations lost to normalized allocation in 14/16 cells.

[R127](../experiments/R127/report.md) Short inverse-size fit reduced mean total MSE by .002931 over frozen short tables without target outcomes.

[R128](../experiments/R128/report.md) Sampled short outcomes reduced total MSE by .004473 at 1936 and 2304 steps vs frozen short estimates.

[R129](../experiments/R129/report.md) The affine gain reversed at all three unseen strengths. At .3 affine lost by .007090.

[R130](../experiments/R130/report.md) Grid interpolation reduced MSE .008840 at rho=.3 but hurt both endpoints.

[R131](../experiments/R131/report.md) Identical four-step laws yield .022221 irreducible hit MSE at L=32. Six-step TV .194921.

[R132](../experiments/R132/report.md) A change relation preserves full six-step TV and reduces ambiguity by .010709. Population covariance selected its complement.

[R133](../experiments/R133/report.md) Raw categorical covariance recovered 86.6% TV on average and exact relation in 15/32 seeds.

[R134](../experiments/R134/report.md) Raw TV retention fell to .094 at L=4 under shared drift. Supplied sign symmetry restored full retention.

[R135](../experiments/R135/report.md) Across scales the learned exclusion retained .9997 TV and recovered the partition in 63/64 seeds.

[R136](../experiments/R136/report.md) Without target hit tables, learned bit cut transfer MSE by .009864 vs pool given drift and orientation.

[R137](../experiments/R137/report.md) Joint bit gain .000029 fell below .0005 with hidden drift.

[R138](../experiments/R138/report.md) 16-view Bayes gain .000278 offset by .000228 extra readout loss. A larger gain at 64 views remains exploratory.

[R139](../experiments/R139/report.md) Overlap added .00424 bits about the latent state but reduced MSE only .000086. Random partners merited a stronger control.

[R140](../experiments/R140/report.md) Conditional bit advantage uncertain. One imperfect first mask contributed most of the gain.

[R141](../experiments/R141/report.md) Only 4/128 exact anchors at low exposure. Registered contrast uncertain, descriptive association .773.

[R142](../experiments/R142/report.md) Four assigned flips increased local advantage by .0007215. Re-fitting recovered .0008426 but not the clean risk.

[R143](../experiments/R143/report.md) Short-only learned local partner beat excluded by .001553 with hidden drift. Keeping overlap gained .001405.

[R144](../experiments/R144/report.md) Shifted excluded minus local MSE .001580. Small mean phase change did not establish individual stability.

[R145](../experiments/R145/report.md) Mean absolute phase cost .000797 exceeded the small signed .000111, with 19 losses and 13 gains.

[R146](../experiments/R146/report.md) Triple scrambling raised local MSE .006931, of which .005646 was conditional risk increase for the fixed summary. Reversal cost zero.

[R147](../experiments/R147/report.md) Sorting improved scrambled MSE by .004208 but worsened aligned by .002638. Augmentation recovered only readout loss.

[R148](../experiments/R148/report.md) 64-world hard routing gain .000303 [.000102,.000504] uncertain at .0005 margin. 256 needed 1536 calibration steps.

[R149](../experiments/R149/report.md) Soft routing beat hard by .000527 but equal blending without calibration trailed soft by only .000137.

[R150](../experiments/R150/report.md) Reusing deployment views beat equal blending by .0000991 on average but hurt aligned sensing.

[R151](../experiments/R151/report.md) Short fitted blend vs raw reuse uncertain. Gains reversed at about 65% scrambled inputs.

[R152](../experiments/R152/report.md) Persistent permutations: center recovery .861 at 64, MSE gain .001007 vs invariant uncertain at .001 margin.

[R153](../experiments/R153/report.md) Same-world center accuracy .849 local vs .332 global. Adaptive alignment hurts global risk despite exchangeability.

[R154](../experiments/R154/report.md) Matched decisions: same-block reuse raises global MSE .00621 and lowers local MSE .00407.

[R155](../experiments/R155/report.md) Weighted inverse ensemble beats hard on average, gain vs invariant uncertain at .001 margin.

[R156](../experiments/R156/report.md) Mixture improves pooled risk .000384 but misses .0005 margin and harms local worlds.

[R157](../experiments/R157/report.md) Fresh models confirm local harm .000830 and global gain .001554 from mixture.

[R158](../experiments/R158/report.md) Global mixture gain at .3 confirmed, equal better still. Local .9 mixture MSE .155213.

[R159](../experiments/R159/report.md) Target dominance rejected. Observation-only MSE .078824 vs target-only .067163, combined .155335.

[R160](../experiments/R160/report.md) At .9 informed raw-view floor .041086 at 16, .015672 at 64.

[R161](../experiments/R161/report.md) At 96 transitions, four spaced views reduce posterior risk by .013782 vs sixteen adjacent views.

[R162](../experiments/R162/report.md) Short labels select spacing 11 in 30/32 runs. Gain .016314 over adjacent 16 but trails fixed widest.

[R163](../experiments/R163/report.md) Regime-specific short-label selection gains .001600 over widest, trails it at .9.

[R164](../experiments/R164/report.md) Conditional selection gains .002702 vs matched search, mainly at .9.

[R165](../experiments/R165/report.md) Known intermediate strengths gain .001249 vs common, advantage over fixed 4x5 uncertain.

[R166](../experiments/R166/report.md) Hidden strength routing .987 at 64 diagnostics, excess .000687. Estimated fixed has lower mean MSE.

[R167](../experiments/R167/report.md) Own interpolation fails, excess .009089 over midpoint, strong dependence on latent law.

[R168](../experiments/R168/report.md) 63 homogeneous peers improve MSE .004041 over midpoint. Mixed benefit smaller, four-world groups harmful.

[R169](../experiments/R169/report.md) Matched context beats mean weight .002695 in homogeneous groups but loses .000609 in balanced groups.

[R170](../experiments/R170/report.md) Exact balance shifts permutation gain downward by .000108 vs iid. Both trail pooled constant.

[R171](../experiments/R171/report.md) Unlabelled variance shrinkage gains .000357 over peer and .001396 over pooled across two deployments.

[R172](../experiments/R172/report.md) Sorting by law induces .979 sharing and .027023 excess over pooled on the same worlds.

[R173](../experiments/R173/report.md) Variance bound never triggered, no empirical benefit, zero-variance t decision undefined.

[R174](../experiments/R174/report.md) Lower-tail screen rejects 32/32 law deployments and 0/32 persistence, empirical law gain .026817.

[R175](../experiments/R175/report.md) Lower-tail screen misses all 25% flip deployments, excess .007698. Initial invalid data retained.

[R176](../experiments/R176/report.md) Two-moment ranking AUC 1 on persistence vs 25% law corruption, 32 paired wins; no threshold tested.

[R177](../experiments/R177/report.md) Frozen two-moment fallback gains .007392 at .25 corruption, no observed persistence cost, misses .40.

[R178](../experiments/R178/report.md) Size 8 correction removes 30/32 false stops, gains .001298 but costs .000157 at .40 flips.

[R179](../experiments/R179/report.md) Spacing 5 to 1 penalty .012845 on persistence groups, both heads and calibration contribute.

[R180](../experiments/R180/report.md) Routing gains .003868 vs fixed five but misidentifies spacing three as five in 32/32.

[R181](../experiments/R181/report.md) Changing strength distribution alone flips spacing three to five. Scale shift alone preserves classification.

[R182](../experiments/R182/report.md) One reference fails to resolve spacing three in 32 trials.

[R183](../experiments/R183/report.md) Paired bracketing identifies spacing three .985 at 256 worlds, independent .826, triple read count.

[R184](../experiments/R184/report.md) Four reads achieve .827 at 256, three paired reads descriptively higher at .857.

[R185](../experiments/R185/report.md) Extra read with equal averaging reduces marginal variance but raises contrast variance and costs 7.03 accuracy points.

[R186](../experiments/R186/report.md) Learned extra weights near .18 at spacing three, gain .03516 vs equal uncertain at .02 margin.

[R187](../experiments/R187/report.md) Fresh 192 seeds confirm .04574 gain vs equal and .01497 vs ignoring at spacing three.

[R188](../experiments/R188/report.md) Identifying the clock does not improve prediction over fixed five, MSE excess .000759.

[R189](../experiments/R189/report.md) Four unknown views beat learned two-plus-two routing by .002417. Added reads help even without refitting.

[R190](../experiments/R190/report.md) Pooling references beats routing by .001088, disjoint better than shared, fixed four best pooled.

[R191](../experiments/R191/report.md) True roles worse than random partition by .001179 and pooled by .002614.

[R192](../experiments/R192/report.md) Swap averaging fixed weights reduces MSE .002353. Role cross term changes sign by spacing.

[R193](../experiments/R193/report.md) Fourfold labels reduce role energy .001411. Spacing five ablation inconclusive at 4x.

[R194](../experiments/R194/report.md) Population role effect reverses: original minus average +.002697 at 1 and -.000399 at 5.

[R195](../experiments/R195/report.md) Role penalty declines across sampled spacings but never reverses at strengths .30 or .45.

[R196](../experiments/R196/report.md) Continuous memory response numerically increasing for five strengths, no crossing at .30 or .45.

[R197](../experiments/R197/report.md) Crossing survives four horizons but moves from .149149 at L16 to .123680 at L48.

[R198](../experiments/R198/report.md) Target-only change opposes sign reversal. Supplied scale terms dominate the small net change at spacing four.

[R199](../experiments/R199/report.md) Inverse scale dominates orientation denominator for the role penalty in R198.

[R200](../experiments/R200/report.md) Same gap marginals but synchronized gaps cost .001291 vs opposite gaps.

[R201](../experiments/R201/report.md) Disjoint clocks with matched gap and span distributions have identical ordered-triple laws under independent scheduling.

[R202](../experiments/R202/report.md) Shared ordered schedule is identifiable but Bayes accuracy only .5013 or less for two views. Removing order restores equality.

[R203](../experiments/R203/report.md) Bayes accuracy .699 and .726 at 256 views, analytic limit .75 from global ambiguity.

[R204](../experiments/R204/report.md) Two equality bits lose .00465 and .00114 at 256. One bit or unordered sum gives chance.

[R205](../experiments/R205/report.md) Greedy codes beat matched random by .037/.036 but trail hand equality by .030/.031.

[R206](../experiments/R206/report.md) Empirical two-view search fails .03 margin at 131072 pairs per class, apparent TV .01144 vs true .00061.

[R207](../experiments/R207/report.md) 16 vs 2 gain .03274 uncertain at .02, exploratory 64 vs 2 .04437.

[R208](../experiments/R208/report.md) 64 vs 2 direction reproduced .03092, interval [.01899,.04285] straddles .02.

[R209](../experiments/R209/report.md) Reversal projection gains .04060 vs naive and .02684 vs wrong swap.

[R210](../experiments/R210/report.md) Reversal recovered 41/64 at 4096 worlds, all errors identity, below .8 criterion.

[R211](../experiments/R211/report.md) Nonlinear signatures recover reversal and identity 96/96 each vs 70/96, at much higher computational cost.

[R212](../experiments/R212/report.md) 16 directions recover 29/32 reversals vs 22/32, downstream gain .01937 uncertain at .015.

[R213](../experiments/R213/report.md) Source-only automatic codes classify shifted clocks at .59256 and .56958, both above .55.

[R214](../experiments/R214/report.md) Strength shift .60 to .75 widens automatic transfer gap .07050 at L32 and 256 views.

[R215](../experiments/R215/report.md) Classifier diversity failed on automatic code, shifted change −.00287, while equality gained .01707.

[R216](../experiments/R216/report.md) Diversifying discovery harms shifted accuracy by .04433, reversal success drops 32 to 20.

[R217](../experiments/R217/report.md) Oracle exchange recovers .01619 uncertain vs .02, still trails single discovery by .02814.

[R218](../experiments/R218/report.md) Population objective removes .05307 empirical diversity penalty. Exact source TV falls by more than half.

[R219](../experiments/R219/report.md) Proved two-view TV factorization, peak .59307, R218 mixture retains .4555 of single signal.

[R220](../experiments/R220/report.md) Three-view objective breaks proportionality, 12753 sampled map pairs reverse at .3 vs .9.

[R221](../experiments/R221/report.md) At .85 the short-view reversal survives 8 but not 16 views. Both individual accuracies increase.

[R222](../experiments/R222/report.md) Three-view ranking correlations .8405 and .7835, but .85 regret .006269.

[R223](../experiments/R223/report.md) Across 64 menus eight vs three source views gains .002846 but costs more and loses on five menus.

[R224](../experiments/R224/report.md) Eight views on 64 vs three on 128 uncertain at wall ratio .936. Exact count workloads unequal.

[R225](../experiments/R225/report.md) Staging gains .003515 over direct eight at matched states but uses 2.68x wall time. Advantage vs direct three uncertain.

[R226](../experiments/R226/report.md) Source-only staged gain .001617 uncertain, mean accuracy .50517.

[R227](../experiments/R227/report.md) Staged exact source decision loses .006677 vs informed, .011453 at .85.

[R228](../experiments/R228/report.md) Source likelihood mixture gains .005703 at .85 but costs .001286 at .60.

[R229](../experiments/R229/report.md) Finite mixture gain .000899 uncertain at .85 and negative .002656 at .35.

[R230](../experiments/R230/report.md) Population ridge recovers .007669 at .85, leaving .001365 to exact mixture rule.

[R231](../experiments/R231/report.md) Reversal gain .001880 straddles .002 margin. Better than wrong swap, uncertain vs independent doubling.

[R232](../experiments/R232/report.md) All 64 staged maps fail deterministic single-symbol reversal, average minimum error .24362. Equality bits succeed.

[R233](../experiments/R233/report.md) Reversal-equivariant search gained .01060 mean informed accuracy over free search.

[R234](../experiments/R234/report.md) Finite augmented exchange gained .01114 shifted accuracy over augmented free.

[R235](../experiments/R235/report.md) Exchange winners gained .07593 informed law accuracy but lost .00755 drift accuracy.

[R236](../experiments/R236/report.md) Law gap already .07083 before selection. Interaction −.00630, CI upper .019685.

[R237](../experiments/R237/report.md) Unseen exchange accuracy .63506 known pair vs .53358 hidden.

[R238](../experiments/R238/report.md) Mixed training gained .01577 overall but lost .03360 at low strength.

[R239](../experiments/R239/report.md) Known strength interpolation reached .71368 mean unseen accuracy, reversed metadata .54506.

[R240](../experiments/R240/report.md) Unlabeled 16-world calibration gained .05422 using 512 extra views per regime.

[R241](../experiments/R241/report.md) Fixed sensors increased regime error but gained .00495 query accuracy over diverse calibration.

[R242](../experiments/R242/report.md) Matching calibration and query sensors gained .02227 at fixed regime error.

[R243](../experiments/R243/report.md) Direct mean calibration gained .05417 over trained matched routing.

[R244](../experiments/R244/report.md) Calibration imbalance cost .03879 mean accuracy with balanced queries.

[R245](../experiments/R245/report.md) Varied training gained .00715 under imbalance, below .01 and worse on balanced calibration.

[R246](../experiments/R246/report.md) Two subtotals gained only .000198 over pooled informed accuracy.

[R247](../experiments/R247/report.md) Silent count gained .000833 informed accuracy, below .002.

[R248](../experiments/R248/report.md) Selected event gained .000350 on unseen maps, below .002.

[R249](../experiments/R249/report.md) Periodic local refresh transferred at .75261 while adjacent-only observations gave .5.

[R250](../experiments/R250/report.md) At matched one-step persistence, heterogeneity .9 reduced accuracy to .56718 and h=1 to chance.

[R251](../experiments/R251/report.md) Spacing by 64 recovered .79659 at h=.9 while full collapse stayed at chance.

[R252](../experiments/R252/report.md) All paths through four states agree, yet distant equality probabilities differ by approximately 5/64.

[R253](../experiments/R253/report.md) Shared rates restored 169/178 of continuous-path TV at fixed transition budget.

[R254](../experiments/R254/report.md) Parity preserved single-group TV exactly but lost two-group evidence.

[R255](../experiments/R255/report.md) Pattern learning retained .883 of optimal separation but recovered exact parity in 24/64 fits.

[R256](../experiments/R256/report.md) Validation recovered 60/64 hidden graphs and .926 of optimal separation.

[R257](../experiments/R257/report.md) 512 unlabeled groups recovered 128/128 graphs under common symbol coding.

[R258](../experiments/R258/report.md) Unknown local bijections reduced raw recovery to 4/128, assignment restored 128/128.

[R259](../experiments/R259/report.md) Absolute correlation recovered only 289/729 binary sensor designs at population level.

[R260](../experiments/R260/report.md) Feasible covariance normalization recovered 256/256 graphs at 2048 unlabeled groups.

[R261](../experiments/R261/report.md) 50/64 balanced projections made graph identity ambiguous even with full joint laws.

[R262](../experiments/R262/report.md) Universal pair identification required three upgrades for 20/64 designs.

[R263](../experiments/R263/report.md) Conditional population plans reduced worst-case upgrades from three to two and mean from 2.0625 to 1.03125.

[R264](../experiments/R264/report.md) Noisy conditional acquisition recovered 501/512 graphs, but fixed plans can skip initial acquisition.

[R265](../experiments/R265/report.md) At 2048 bits fixed exceeded adaptive graph recovery by .14844, dual reached .99902.

[R266](../experiments/R266/report.md) Dual observation TV .02966 exceeded two single-channel groups at equal 12 readings.

[R267](../experiments/R267/report.md) At 8192 labels per law dual change counts gained .02530 signed separation over repeated counts.

[R268](../experiments/R268/report.md) Unlabeled alignment restored frozen separation .028186 at 128 and 512 groups.

[R269](../experiments/R269/report.md) 25 percent replacement retained .2197 of clean TV with hidden masks, .2659 disclosed.

[R270](../experiments/R270/report.md) For one group parity and endpoint rules exchange optimality at half uniform replacement.

[R271](../experiments/R271/report.md) Site-specific omission preserved one-group TV on all 729 profiles.

[R272](../experiments/R272/report.md) Unlabeled calibration recovered 507/512 joint switches, gaining .001423 signed separation over endpoints.

[R273](../experiments/R273/report.md) Middle observations at .75 improve two-group evidence, but three endpoint groups win at equal readings.

[R274](../experiments/R274/report.md) Unique fixed-policy crossover certified between .51949739456 and .51949740947.

[R275](../experiments/R275/report.md) Conditional observation gained .000171 TV at .5, below the .0005 criterion.

[R276](../experiments/R276/report.md) At .52 causal whole-group TV matched fixed but missed buffered by .000274.

[R277](../experiments/R277/report.md) Within-group scheduling reduced expected cost at .5 but did not beat fixed TV at twelve readings.

[R278](../experiments/R278/report.md) Path-level decisions beat fixed schedules on 23/45 cells, maximum TV gain .001070 at budget 11.

[R279](../experiments/R279/report.md) A single choice attained R278 peak TV and transferred positively to four neighboring rates.

[R280](../experiments/R280/report.md) Learned routing gained .000955 signed separation with 65536 full groups per law.

[R281](../experiments/R281/report.md) Frozen routing helped at .35 but hurt at .75 where decoder mismatch dominated.

[R282](../experiments/R282/report.md) Unlabeled decoder adaptation gained .004485 at .75 but differed little from adapted fixed.

[R283](../experiments/R283/report.md) Shared-mask decoder regret .000354 at .75, larger .001697 at .35 despite identical marginals.

[R284](../experiments/R284/report.md) Paired calibration gained .001405 at .40 shared noise, with small losses under independent noise.

[R285](../experiments/R285/report.md) Physical and measurement shifts matched both R284 summaries yet caused six decision conflicts at scale .25.

[R286](../experiments/R286/report.md) Endpoint calibration gained .06425 relative separation at 512, below .08 and only .000101 absolute.

[R287](../experiments/R287/report.md) Passive L² transitions imply absolute risk above .23 at exponential horizon for all L>=24.

[R288](../experiments/R288/report.md) Short-clock interpolation reached .01471 MAE at L32 with extra access and fixed scaling.

[R289](../experiments/R289/report.md) Clock ambiguity forced .26558 absolute risk at L32 even with unlimited L4 samples.

[R290](../experiments/R290/report.md) Clock 7 minimized risk across measured budgets with known amplitude, reaching .002808 at 65536.

[R291](../experiments/R291/report.md) Unknown amplitude broke clock 7, split 4+7 lowered MAE .12397 to .01900 at equal budget.

[R292](../experiments/R292/report.md) Continuous hidden factors raised clipped 4+7 MAE to .10380, above .05.

[R293](../experiments/R293/report.md) With controlled clocks and known scaling O(L²) observations suffice for fixed endpoint error and confidence.

[R294](../experiments/R294/report.md) Controlled independent state readings require and suffice at order L² for worst-case .1 expected error in the R293 family.

[R295](../experiments/R295/report.md) Unknown quadratic log curvature raises the minimax observation order to Theta(L^4) for this family.

[R296](../experiments/R296/report.md) Late divergence gave a two-world Theta(2^(L/2) L²) observation requirement for state or flag measurements.

[R297](../experiments/R297/report.md) Known stratum intervention reached .002187 endpoint risk in 64 controlled calls, assuming known event placement.

[R298](../experiments/R298/report.md) Unknown uniform placement restored Theta(2^L) controlled observation cost at the target clock.

[R299](../experiments/R299/report.md) With b correct location bits controlled target-clock cost scales as Theta(2^(L+1−b)).

[R300](../experiments/R300/report.md) At .8 metadata reliability the localized 22-reading rule reached .03546 exact risk, simulation .03464.

[R301](../experiments/R301/report.md) Greedy placement exceeded contiguous MAE by .03334 and failed under a hidden coordinate shift.

[R302](../experiments/R302/report.md) Pair gain .00799 over restarts with interval spanning .005, shifted risk .16430.

[R303](../experiments/R303/report.md) Independent pair gain .01110 over restarts, equal medians but fewer severe failures.

[R304](../experiments/R304/report.md) Mixed conventions improved mean unseen shift MAE by .02844 but harmed +2 and −4.

[R305](../experiments/R305/report.md) Two population minimizers had identical intermediate MAE .052436 across all 735471 candidate schedules.

[R306](../experiments/R306/report.md) Exact local optimization gained .01347 intermediate MAE and selected population optima on 128/128 seeds.

[R307](../experiments/R307/report.md) Spectral ordering matched known-order placement within .005 while dropping .175 percent of informative rows.

[R308](../experiments/R308/report.md) Centering gain at 1 percent spurious detections was uncertain and reversed at 5 percent.

[R309](../experiments/R309/report.md) Threshold gain .00467 below criterion; pair-greedy on noisy panels unexpectedly reached .05175.

[R310](../experiments/R310/report.md) Adding 5 percent training detections improved intermediate MAE by .01882 in paired confirmation.

[R311](../experiments/R311/report.md) Expected positive-noise scoring gained .01606 with improvements concentrated in extension rather than initialization.

[R312](../experiments/R312/report.md) Separated geometry reduced extension gain to .002385, below .005 despite identical passive laws.

[R313](../experiments/R313/report.md) Mixed placement reduced mean unseen risk to .05930 vs .08143/.06350 over 33 held-out layouts.

[R314](../experiments/R314/report.md) Validation gain .00110 uncertain, selected MAE .06793 vs fixed .05969.

[R315](../experiments/R315/report.md) Changing validation conventions reduced unseen intermediate MAE by .01198; changing set alone did not.

[R316](../experiments/R316/report.md) Odd-all selection improved interior performance but increased external MAE by .006248.

[R317](../experiments/R317/report.md) 16 unlabeled panels reduced external MAE .15349 to .04788, at 1152 extra startup readings.

[R318](../experiments/R318/report.md) After calibration a contiguous baseline beat learned placement by .001071 external MAE and avoided source search.

[R319](../experiments/R319/report.md) Two centers reduced gap-20 risk by .07257 but slightly hurt at gap 4.

[R320](../experiments/R320/report.md) Staggering improved gap-20 MAE by .01915 but a single dominant cluster performed better.

[R321](../experiments/R321/report.md) Independent unlabeled validation improved average MAE .00339, concentrated at gap 4.

[R322](../experiments/R322/report.md) Within-panel span reduced MAE by .00486 at matched cost but selected the worse center at unseen gap 8.

[R323](../experiments/R323/report.md) Despite 97.53 percent gap recovery, six-candidate planning increased MAE .002574 over span routing.

[R324](../experiments/R324/report.md) True anchor improved ranking by .00442 over true gap at fixed schedules.

[R325](../experiments/R325/report.md) Likelihood reduced anchor error from 1.047 to .222 sites and MAE by .004964.

[R326](../experiments/R326/report.md) At .001 contamination strict fallback .50050 uncertain, filtering limited query error to .06002.

[R327](../experiments/R327/report.md) Joint noise model gained .00249 over filtering, reaching .06006 under .005 contamination.

[R328](../experiments/R328/report.md) Source-only learned ranking gained .002669 vs span across disjoint target supports and shifts.

[R329](../experiments/R329/report.md) R329: Three-panel routing closed only 4.75% of the learned advantage in replay.

[R330](../experiments/R330/report.md) R330: Independent conditional ranking reduced MAE by .011761 vs marginal and .002645 vs threshold two.

[R331](../experiments/R331/report.md) R331: Within-geometry exchange retained 36.27% of the global penalty.

[R332](../experiments/R332/report.md) R332: At spacing three learned ranking beat threshold two by .004548 but oracle regret rose to .009481.

[R333](../experiments/R333/report.md) R333: Duplicate minus random .000139, left minus right .003287 on unseen OR pooling.

[R334](../experiments/R334/report.md) R334: Reconstruction preference reversed under reflection, with oriented gains .003545 and .003350.

[R335](../experiments/R335/report.md) R335: Blind reconstruction gained .001577 on replay but gap four gain was slightly negative.

[R336](../experiments/R336/report.md) R336: Independent blind gain .001712, long minus short .002159. Gap four harm did not replicate.

[R337](../experiments/R337/report.md) R337: Raw classifier gain .000779 uncertain vs .001. Centering exploratory gain .001677.

[R338](../experiments/R338/report.md) R338: Centering reduced MAE by .000804 and coordinate flip rate by .21520 on independent deployments.

[R339](../experiments/R339/report.md) R339: Zero shift mismatches but peak cut raised MAE .000764, uncertain against .0005 margin.

[R340](../experiments/R340/report.md) R340: Empty cut improved over peak by .000627 but the .0005 margin remains uncertain.

[R341](../experiments/R341/report.md) R341: Independent MAE advantage .000648 for empty versus peak cut on equivalent rotation orbits.

[R342](../experiments/R342/report.md) R342: Fine cut gap .12880 vs pooled .18138. Interaction uncertain at .05 criterion.

[R343](../experiments/R343/report.md) R343: Duplicated pooled accuracy .83073 beat fine .80642 and equivalent single-site .81200.

[R344](../experiments/R344/report.md) R344: Direction gains did not establish endpoint gains. Of 633 corrections vs fine, 442 tied and 75 worsened risk.

[R345](../experiments/R345/report.md) R345: Perfect direction with fixed side convention captured 41.34% of oracle headroom.

[R346](../experiments/R346/report.md) R346: Utility learning gained .000702 in MAE despite lower direction agreement on reused cells.

[R347](../experiments/R347/report.md) R347: Matched utility advantage .000434 [.000256,.000611] with .14054 less orientation agreement. Joint margin uncertain.

[R348](../experiments/R348/report.md) R348: Nested 16-query utility passed .0002 noninferiority vs 64 and beat direction on replay.

[R349](../experiments/R349/report.md) R349: Direct joint subset construction gained .009358 vs marginal, with 54.04% novel layouts and a gap-six reversal.

[R350](../experiments/R350/report.md) R350: Disrupting within-query correspondence at fixed column frequencies raised MAE .009262 on fresh draws.

[R351](../experiments/R351/report.md) R351: With query and site totals fixed, disrupting co-occurrence raised expected MAE .009528.

[R352](../experiments/R352/report.md) R352: Unseen pair OR incurred .001086 MAE loss within .003 tolerance, retaining .010079 joint gain.

[R353](../experiments/R353/report.md) R353: Width three already exceeded tolerance at +.007442 MAE. Width six +.026215.

[R354](../experiments/R354/report.md) R354: Unit mass recovered 82.62% of width-six duplicate loss using identical 160 bits.

[R355](../experiments/R355/report.md) R355: Staggering gain .000471 uncertain. Fixed unit MAE .068233 vs duplicate .089974 on fresh draws.

[R356](../experiments/R356/report.md) R356: All eight source validations selected unit mass, reproducing fixed unit schedules at 1228800 extra readings per fit.

[R357](../experiments/R357/report.md) R357: Leaf agreement chose 1.5 in eight fits and lost .002250 MAE to unit, failing noninferiority.

[R358](../experiments/R358/report.md) R358: Estimated source utility selected unit in all eight replays and beat leaf agreement by .002250.

[R359](../experiments/R359/report.md) R359: Utility selected unit in eight new fits and beat leaf agreement by .002618. No observed gain over fixed unit.

[R360](../experiments/R360/report.md) R360: Adaptive expansion missed the .0003 margin against fixed unit across widths despite five fits varying choices.

[R361](../experiments/R361/report.md) R361: Cycling beat fixed sparse by .014840 but missed pooled accuracy by .026072 at one sixth of nominal reads.

[R362](../experiments/R362/report.md) R362: Source activity weighting beat uniform by .006178 and cycling by .005971. Fixed top ten had most hits but worst risk.

[R363](../experiments/R363/report.md) R363: Fresh activity weighting gained .006339, matched sparse training another .009894; benefits also appeared under a mask change.

[R364](../experiments/R364/report.md) R364: Varying training schedules met .002 noninferiority to exact masks and gained .010248 vs fine on replay.

[R365](../experiments/R365/report.md) R365: Held-out windows favored varied over fixed by .003986. Improvement vs fine uncertain at .003.

[R366](../experiments/R366/report.md) R366: Windows produced more multi-hit panels but failed the .002 gain criterion against masks with matched exposure.

[R367](../experiments/R367/report.md) R367: Exact Bayes error rose from 1/18 to 25/192 yet optimal two-hit success stayed 225/512.

[R368](../experiments/R368/report.md) R368: Exact association advantage positive at thresholds one, three, four but zero at two.

[R369](../experiments/R369/report.md) R369: One bit preserved all four utilities under equal priors, but reversing MAP tie handling lost value.

[R370](../experiments/R370/report.md) R370: Each prior tested admits two symbols, but a frozen code covering priors 1/4 and 3/4 needs three.

[R371](../experiments/R371/report.md) R371: All relevant task boundaries coincide at p=2/3. No individual prior requires three symbols.

[R372](../experiments/R372/report.md) R372: 87/147 geometry-prior cells need more than two symbols, including 47/91 with exactly three likelihood groups.

[R373](../experiments/R373/report.md) R373: Unrestricted enumeration confirmed all R372 values. Late task disclosure increased required alphabet in 47/147 cases.

[R374](../experiments/R374/report.md) R374: Nine of 588 withheld-task folds had unequal transfer among minimum source codes, six with a lossless choice.

[R375](../experiments/R375/report.md) R375: Brier minimization missed the best withheld value in five folds, four strictly.

[R376](../experiments/R376/report.md) R376: One extra symbol reduced lossy folds from 113 to 43 under Brier reoptimization with no increases.

[R377](../experiments/R377/report.md) R377: Five of 984 increments worsened transfer, three with unique Brier optima at both budgets.

[R378](../experiments/R378/report.md) R378: Independent exhaustive audit reproduced strict Brier improvement with class error unchanged at 1/6, and identified conflicting block 6.

[R379](../experiments/R379/report.md) R379: Six minus five regret +.00015348 at 8192 examples, exploratory −.00028647 at 128.

[R380](../experiments/R380/report.md) R380: Independent tie averaging confirmed six-minus-five sign change from −.00022215 to +.00017434.

[R381](../experiments/R381/report.md) R381: Free-six regret rose .00008764 with more labels. Nested selection improved late regret .00021011 at a Brier cost.

[R382](../experiments/R382/report.md) R382: With 512 independent readout labels nested beat free by .00018701 but trailed five.

[R383](../experiments/R383/report.md) R383: Scan-only action fitting retained .00016550 nested gain at 8192 examples, uncertain at 512.

[R384](../experiments/R384/report.md) R384: At 512 uniform-start scans, translation averaging reduced nested regret by .009500 and restored a positive nested advantage.

[R385](../experiments/R385/report.md) R385: A quarter point-mass mixture reversed the augmentation gain into .127037 excess regret.

[R386](../experiments/R386/report.md) R386: Validation gained .005549 at zero bias but lost .001408 averaged over five laws.

[R387](../experiments/R387/report.md) R387: Maximum-count gate gained .001322 over five laws with 524288 null scans, still lost at weak bias.

[R388](../experiments/R388/report.md) R388: All marginal probabilities 15/64 yet the gate incurred .065726 harm under even starts. Known even shifts retained low regret.

[R389](../experiments/R389/report.md) R389: Pair tests selected even shifts in 255/256 paths under parity, all shifts on uniform and identity at quarter bias.

[R390](../experiments/R390/report.md) R390: At weak 1/16 bias and 512 scans coincidence selection lost .012358 vs raw, outside tolerance.

[R391](../experiments/R391/report.md) R391: Half averaging improved by .006317 over raw and .020443 over full at 1/16 bias.

[R392](../experiments/R392/report.md) R392: Raw tie resolution lowered 1/16 risk from .035926 to .015340, orbit-only .015346.

[R393](../experiments/R393/report.md) R393: Population phase optimization still loses 225/524288 at 1/16 mixture when fully averaged shape is required.

[R394](../experiments/R394/report.md) R394: Exact onset 1/25 for both codes, rejecting the below-1/32 hypothesis.

[R395](../experiments/R395/report.md) R395: Variance shrinkage gained .006044 vs raw but lost .001287 vs fixed 75% averaging.

[R396](../experiments/R396/report.md) R396: Adaptive MSE .001021 vs fixed .004929 despite worse mean action regret.

[R397](../experiments/R397/report.md) R397: Validation-trained residual selector gained .004329 vs fixed .25 and .001306 vs source constant on unseen strengths.

[R398](../experiments/R398/report.md) R398: Split bias reversed the learned advantage, losing .016000 to the source constant across eight fits.

[R399](../experiments/R399/report.md) R399: Coincidence-selected subgroups beat the constant by .003650 on split-bias replay.

[R400](../experiments/R400/report.md) R400: Subgroup choice beat raw by .009987 at 5:3 but rejected useful half-turn smoothing in 252/256 cases at 6:2.

[R401](../experiments/R401/report.md) R401: Half-turn averaging preserves optimal actions through 6:2 despite asymmetry. Nested boundary t=781/1416.

[R402](../experiments/R402/report.md) R402: Four-fold validation gained .001519 vs subgroup gate, losing in three of five laws and using 11.28 vs 1.54 s for selection.

[R403](../experiments/R403/report.md) R403: Independent validation gain .001312 at equal weights reversed to −.001084 excluding 6:2, estimated crossing p=.09048.

[R404](../experiments/R404/report.md) R404: Distance-seven validation exceeded raw by .003262 despite selecting half-turn only 8.67% of the time.

[R405](../experiments/R405/report.md) R405: Margin eight retained 66.3% of distance-eight benefit on replay but all 35 remaining distance-seven switches harmed.

[R406](../experiments/R406/report.md) R406: Margin replicated, but all 25 distance-seven switches harmed. Distance-eight retained 63.2% gain.

[R407](../experiments/R407/report.md) R407: Within-law rate-matched margin advantage −.000034 with interval spanning zero.

[R408](../experiments/R408/report.md) R408: Own minus exchanged gain .000029 with interval spanning zero despite 20.08% disagreement.

[R409](../experiments/R409/report.md) R409: With a two-site narrow support, discrimination gained .006897 endpoint MAE at L=32 but used extra labeled scans.

[R410](../experiments/R410/report.md) R410: Balanced readout at fixed total reduced L32 MAE by .005478 vs wide-only despite higher misses.

[R411](../experiments/R411/report.md) Sharing 64 narrow scans beat separate balanced training by .001199 endpoint MAE.

[R412](../experiments/R412/report.md) Pooling reversed sign with sample size for gaps 4 and 5, with harm .000324 at 2048 per class.

[R413](../experiments/R413/report.md) Learned sharing beat fixed choices on held-out spacing pairs but yielded no clear gain over budget alone.

[R414](../experiments/R414/report.md) Frozen dependence tree gain over count-only below .00001 at 2048 per class.

[R415](../experiments/R415/report.md) Short destination observations beat the binary identifiability floor by .089671 at level 32 for two jump laws.

[R416](../experiments/R416/report.md) At 16 probes per state empirical transitions lost to the privileged binary oracle at weak contrast and won at strong contrast.

[R417](../experiments/R417/report.md) Matched destination sensing gained .004338 at 16, pooled empirical gained .000961 at 64.

[R418](../experiments/R418/report.md) All 512 one-bit searches found jump-type indicators, reducing MAE by .003520 on new strengths.

[R419](../experiments/R419/report.md) Two-block bit switching reduced shifted-rate MAE by .002444 versus frozen sensing.

[R420](../experiments/R420/report.md) Half and parity probe drift reverse the ranking of equal-cost schedules by about .0032 MAE.

[R421](../experiments/R421/report.md) Schedule search gained .000428 on known periods and had uncertain transfer to held-out periods.

[R422](../experiments/R422/report.md) Complementation gained .000336 on common drift and lost .000408 on opposed drift.

[R423](../experiments/R423/report.md) Exact four-mode risks .00486423 aligned, .00443525 orthogonal, .00455763 independent.

[R424](../experiments/R424/report.md) Alignment fell to .003052 but single-panel comparison uncertain and double beat adaptive by .001186.

[R425](../experiments/R425/report.md) Calibration reuse crossed over at 11.638 queries against one prespecified extra panel under stable drift.

[R426](../experiments/R426/report.md) At 10% uniform mode refresh even ideal fixed calibration cannot recover its probe cost, at 5% learned reuse won by query 20.

[R427](../experiments/R427/report.md) Online bit reuse gained .00004586 at 10% refresh, full-refresh conditional interval narrowly missed analytic zero.

[R428](../experiments/R428/report.md) Independent realized online gain .00005926 at 10% refresh, full-refresh alignment difference within ±.01.

[R429](../experiments/R429/report.md) Continuous mixtures without candidate endpoints retained online MAE gain .000190 over random schedules.

[R430](../experiments/R430/report.md) Unknown-rate online MAE .039256 exceeded local full counts by .017215 and also exceeded change-only.

[R431](../experiments/R431/report.md) 48 change plus 16 jump-two bits worsened MAE by .010872 over pure change.

[R432](../experiments/R432/report.md) Jump-one beat jump-two by .011048 at 48/16, with lower rate sensitivity.

[R433](../experiments/R433/report.md) Eight-step search chose 32/32 jump-one, matching manual and gaining .003817 over pure change at 2^32.

[R434](../experiments/R434/report.md) Matching expected activations instead of holding the slow clock fixed reduced MAE by .003765 across 32 searches.

[R435](../experiments/R435/report.md) Sixteen short trajectories per law beat pure change by .002314 while single-path search worsened mean MAE.

[R436](../experiments/R436/report.md) At matched source event counts breadth minus repetition .001833 with interval spanning .001.

### R429–436 audit of the transfer claim
The sensor decision moved from choosing among supplied endpoints to estimating unknown transition probabilities. R430 invalidates a direct communication comparison when full edges can be aggregated locally. R431–432 hold payload fixed and show that swapping one binary detector changes how rate errors propagate. R433 selected the same schedule as the exploratory manual choice. R434's fixed-clock control makes the dependence on privileged acceleration explicit. R435–436 replace exact training returns with short observations, retaining the known decoder and full source access. These results concern transfer of a sensing decision to a longer horizon. They do not establish that a machine inferred the time law, or that another state space would transfer. The next structural test should change transition symmetry while keeping observations and costs paired.

[R437](../experiments/R437/report.md) Independent matched-event breadth minus repetition .002575 [.001916,.003235] over 256 searches.

[R438](../experiments/R438/report.md) Pooled displacement ambiguity floor .086705 for fixed start, row MAE .014501 at 256 per state.

[R439](../experiments/R439/report.md) Opposite-state grouping won every search and beat separate rows even under adjacent symmetry at 16 probes.

[R440](../experiments/R440/report.md) Frozen grouping won at 16 and lost at 1024 on adjacent laws, population MAE .016544 concentrated at phase one.

[R441](../experiments/R441/report.md) Unlabeled regrouping beat frozen and separate rows at 256, factorized pooling helped when rates were shared.

[R442](../experiments/R442/report.md) Crossed mechanisms favored separate group discovery by .005017 over rows and .116670 over joint pooling at 256.

[R443](../experiments/R443/report.md) At .12 deviations separate pooling lost .014016 to rows, reversing its .004805 gain at exact symmetry.

[R444](../experiments/R444/report.md) Component-specific grouping saved .013610 under rate-only and .001502 under jump-only deviations versus grouping both.

[R445](../experiments/R445/report.md) Short-trained tree lost .000762 to fixed half sharing on intermediate strengths.

[R446](../experiments/R446/report.md) Graded source coverage improved mean over extremes by .000266 but both registered thresholds remain unresolved.

[R447](../experiments/R447/report.md) Graded assignment lost .000085 to exact matched-frequency reassignment while extreme gained descriptively.

[R448](../experiments/R448/report.md) Across 16 fits graded MAE improved .000408 but case targeting weakened .000323. Fixed half remained best on average.

[R449](../experiments/R449/report.md) Directional features improved targeting by .000151 but did not establish superiority to fixed half.

[R450](../experiments/R450/report.md) Even active probes had global MAE floor .065675 despite zero active eight-step separation, mixed probes saved .062421.

[R451](../experiments/R451/report.md) Two- and three-step ratio at 512 paths beat the even-only floor by .024854 but lost to naive at 32 and 128.

[R452](../experiments/R452/report.md) Root orientation beat ridge by .050168 at 32 and .025114 at 512 paths per length.

[R453](../experiments/R453/report.md) Root recovery transferred to 8 and 16 states, saving .032753 and .028087 MAE under sparse tails.

[R454](../experiments/R454/report.md) On diffuse size-16 laws root lost .002792 MAE to uniform, with jump TV .440132 versus .355722.

[R455](../experiments/R455/report.md) Zero-event bit gained .008845 on return but only .000048 on average over other destinations.

[R456](../experiments/R456/report.md) Cycling binary questions beat fixed zero by .031358 endpoint TV but lost .032377 to equal-bit full reports.

[R457](../experiments/R457/report.md) After calibration Hadamard retained a .000786 diffuse gain but shifted sparse MAE in endpoint TV more than doubled for both binary arms.

[R458](../experiments/R458/report.md) Count-based shrinkage saved .102341 sparse endpoint TV at .000890 diffuse penalty versus fixed tuning, still lost to no shrinkage on sparse.

[R459](../experiments/R459/report.md) Equal concentration and identical active TV still gave a .019659 endpoint TV gap under displacement translation.

[R460](../experiments/R460/report.md) Parity-resolved TV gap below 1.2e-16, marginal cancellation differed by .020088 under translation.
