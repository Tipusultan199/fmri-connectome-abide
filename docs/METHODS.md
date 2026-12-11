# Methods

This document describes what the code does and why. Numbers such as sample sizes are
reported by each run in `results/<run>/RESULTS.md`.

## 1. Data

**Source.** ABIDE I (Di Martino et al., 2014) as released by the Preprocessed Connectomes
Project (PCP; Craddock et al., 2013), downloaded with `nilearn.datasets.fetch_abide_pcp`.

**Preprocessing (done by PCP).** The C-PAC pipeline with nuisance regression, band-pass
filtering (0.01–0.1 Hz) and **no global signal regression** (`filt_noglobal`). GSR is avoided
because it can introduce negative correlations and distort group differences.

**Participants.** Only participants who passed every PCP quality rater's check
(`quality_checked=True`; 871 of 1,112). Diagnosis: autism (`DX_GROUP = 1`) vs. typically
developing controls (`DX_GROUP = 2`).

**Regions.** Mean time series in three parcellations distributed by PCP: Craddock CC200
(200 functionally defined regions; Craddock et al., 2012), AAL (116 anatomical regions) and
Harvard-Oxford (111 regions; one of them is empty in more than 5% of the scans and is
dropped by QC). Region names and MNI coordinates come from the PCP atlas files and
are used only for interpretation, never for prediction.

## 2. Quality control

Applied identically for all atlases, so every atlas is evaluated on the same participants:

1. Exclude scans with fewer than 50 volumes.
2. A region is *empty* for a participant when its signal is flat or non-finite (typically
   outside that participant's field of view). Regions empty in more than 5% of participants are
   dropped for everyone.
3. Participants with any remaining empty region are excluded.

The QC table of each run (`tables/qc.md`) lists the participants and regions left after every
step.

## 3. Connectivity features

For each participant, the region signals are z-scored and a Ledoit-Wolf shrunk covariance is
estimated (nilearn `ConnectivityMeasure`). Three measures are compared:

- **Correlation**: Pearson correlation.
- **Partial correlation**: correlation between two regions after removing all others; sparser
  and closer to direct coupling, but noisier.
- **Tangent space** (Varoquaux et al., 2010): each covariance is projected onto the tangent
  space at the group geometric mean. It respects the geometry of covariance matrices and
  performed best in large benchmarks (Dadi et al., 2019).

The strictly lower triangle of each matrix is the feature vector (19,900 features for CC200 if
QC drops no region).
The tangent reference is a group statistic, so it is **fitted on the training fold only**. The
other two measures are per-participant, but go through the same fit-on-training code path.

## 4. Classifiers

| Classifier | Preprocessing | Hyper-parameter selection |
|---|---|---|
| L2 logistic regression | standardisation | C ∈ {1e-5 … 1}, inner stratified 5-fold CV, ROC AUC |
| Linear SVM | standardisation | C ∈ {1e-5 … 0.1}, inner stratified 5-fold CV, ROC AUC |
| Ridge classifier | standardisation | α ∈ {1 … 1e6}, efficient leave-one-out CV |
| Random forest | none | fixed: 500 trees, √p features per split |

Linear models with strong L2 regularisation are the standard for connectomes, where features
far outnumber participants. The random forest is a non-linear reference. Classes are not
re-weighted; balanced accuracy is the primary metric instead.

C is tuned on ROC AUC, which ignores the decision threshold. When the inner CV prefers very
strong regularisation, the decision scores shrink towards the intercept and most
predictions fall in the larger (control) group, so balanced accuracy ends up well below AUC.
In the reported run this happens to the weakest pipelines (partial correlation with
logistic regression, sensitivity about 0.15), not to the leading ones.

## 5. Validation

Two outer schemes, with the same splits reused for every pipeline and baseline (paired
comparisons):

- **Repeated stratified 10-fold CV** (5 repeats, 50 folds). Strata are site × diagnosis, so each
  test fold has the same site and diagnosis mix as the whole sample.
- **Leave-one-site-out (LOSO)** over the 17 institutions. Sub-samples of one institution
  (UM_1/UM_2, LEUVEN_1/LEUVEN_2, UCLA_1/UCLA_2) are held out together: they share scanners and
  staff. LOSO measures generalisation to an unseen scanner and population, the realistic
  deployment scenario.

Nested CV: all fitting (connectome reference, scaler, harmoniser, confound model, classifier,
hyper-parameters) happens inside the outer training fold.

## 6. Metrics and uncertainty

**Balanced accuracy** (mean of sensitivity and specificity) is the primary metric because the
classes are unequal overall and within sites. Accuracy, ROC AUC, sensitivity (autism recall)
and specificity (control recall) are also reported.

- **Stratified CV:** the mean over the 50 folds, with a 95% *corrected resampled t* interval
  (Nadeau & Bengio, 2003). Training sets of different folds overlap, so the naive standard error
  is too small. The variance is inflated by `n_test / n_train`.
- **LOSO:** metrics are pooled over all held-out participants. The 95% interval comes from a
  bootstrap over **sites** (2000 resamples), because sites, not participants, are the
  independent units. Decision scores of different fold models are not on a common scale, so
  LOSO AUC is the size-weighted mean of per-site AUCs.

All intervals are clipped to [0, 1].

## 7. Is the model using confounds?

- **Nuisance-only baselines** on the same splits: majority class; head motion (mean framewise
  displacement); age + sex; site; and all of these together (logistic regression). If any came
  close to the connectome model, the classifier could be exploiting that confound.
- **Permutation test** for the selected pipeline: diagnosis labels are shuffled *within site*
  1000 times (200 if the selected classifier is the random forest), which keeps each site's
  diagnosis ratio. Each time, the first repeat of the stratified 10-fold CV is re-run with the
  pipeline's modal hyper-parameters from the main run. The observed score is computed the same
  way on the true labels, and p = (1 + #null ≥ observed) / (1 + #permutations). The connectome
  does not depend on labels, so fold features are computed once and reused.
- **Robustness** of the selected pipeline on the stratified folds:
  - *Deconfounding*: age, sex and mean FD are regressed out of every connection, with the
    regression fitted on the training fold (cross-validated confound regression; Snoek et al.,
    2019).
  - *ComBat* (Johnson et al., 2007; Fortin et al., 2018): additive and multiplicative site
    effects are estimated per connection on the training fold, with empirical-Bayes shrinkage
    and with age and sex preserved, then removed from both training and test participants.
    Diagnosis is deliberately not a ComBat covariate, so test participants are harmonised
    without their labels.

## 8. Model selection

The best pipeline is the one with the highest mean balanced accuracy under stratified CV
(ties broken by AUC). Its LOSO result is reported alongside. Choosing the best of 36 pipelines
on the same data makes its own estimate slightly optimistic, so the full leaderboard is always
reported.

## 9. Interpretation

The selected pipeline is refitted on all participants with its modal hyper-parameters.

- **Activation patterns** (Haufe et al., 2014): for linear models, the covariance between each
  (standardised) connection and the decision score, divided by the score variance. Raw weights
  of a regularised linear model on correlated features are not interpretable on their own;
  patterns are. A positive pattern means the connection is stronger in the autism group, as
  seen by the model. For the random forest, impurity importance signed by the direction of the
  group difference is used instead.
- **Cohen's d** for every connection (autism − control) as a model-free effect size.
- **Region strength**: the summed absolute pattern of each region's connections.
- **Glass brain** of the top connections at the regions' centres of mass.

These describe what the model uses. They are not causal statements about autism.

## 10. Reproducibility

- One YAML file per experiment (`configs/`); unknown keys are rejected so a typo cannot silently
  fall back to a default.
- Fixed random seeds; pinned package versions (`requirements.txt`); `run_info.json` records
  package versions and the git commit.
- Each stage writes its outputs and can be re-run on its own (`--stages ...`).
- Tests on synthetic multi-site data with a planted effect, site effects, a motion confound and
  empty regions; CI runs them, a linter and a full smoke run on every push.
