# Results: `default`

_Generated 2026-12-11 20:32 UTC by abide-connectome 1.0.0. Figures and tables are produced by the code; do not edit by hand._

## Headline

- **Data:** ABIDE I Preprocessed (C-PAC, band-pass filtered, no GSR, quality-checked): 805 subjects (376 autism, 429 control) from 17 sites after QC
- **Best pipeline** (highest mean balanced accuracy under stratified k-fold CV): **Craddock CC200 · Tangent · Linear SVM**
- **Stratified k-fold CV:** balanced accuracy 0.708 [0.677, 0.739], accuracy 0.707, AUC 0.781, sensitivity 0.711, specificity 0.705
- **Leave-one-site-out:** balanced accuracy 0.695 [0.635, 0.730], accuracy 0.693, AUC 0.772, sensitivity 0.718, specificity 0.671
- **Permutation test** (1000 label permutations within site; first repeat of stratified 10-fold CV): observed balanced accuracy 0.703 vs. null mean 0.512, p = 0.001 (the smallest possible with 1000 permutations)
- **Nuisance-only reference** (age + sex + head motion + site, stratified CV): balanced accuracy 0.549 [0.524, 0.574]

![Benchmark](figures/benchmark.png)

## All pipelines

Balanced accuracy is the primary metric. Stratified CV: mean over 50 outer folds with a corrected resampled-t 95% CI (Nadeau & Bengio, 2003). Leave-one-site-out: pooled over held-out subjects with a site-level bootstrap 95% CI; its AUC is the size-weighted mean of per-site AUCs. Hyper-parameters are tuned on AUC, which ignores the decision threshold: where the tuning picks very strong regularisation (e.g. partial correlation with logistic regression), most predictions fall in the larger (control) group and balanced accuracy stays well below AUC.

| pipeline | Stratified balanced accuracy [95% CI] | Stratified AUC | LOSO balanced accuracy [95% CI] | LOSO AUC |
|---|---|---|---|---|
| Craddock CC200 · Tangent · Linear SVM | 0.708 [0.677, 0.739] | 0.781 | 0.695 [0.635, 0.730] | 0.772 |
| Craddock CC200 · Tangent · Ridge | 0.704 [0.671, 0.738] | 0.779 | 0.692 [0.638, 0.722] | 0.769 |
| Craddock CC200 · Tangent · Logistic (L2) | 0.703 [0.670, 0.736] | 0.781 | 0.689 [0.630, 0.723] | 0.772 |
| Craddock CC200 · Correlation · Ridge | 0.702 [0.670, 0.733] | 0.770 | 0.679 [0.644, 0.709] | 0.762 |
| Craddock CC200 · Correlation · Logistic (L2) | 0.699 [0.668, 0.730] | 0.766 | 0.681 [0.638, 0.716] | 0.761 |
| Craddock CC200 · Correlation · Linear SVM | 0.695 [0.664, 0.726] | 0.764 | 0.675 [0.631, 0.710] | 0.754 |
| Harvard-Oxford · Correlation · Ridge | 0.685 [0.655, 0.715] | 0.753 | 0.669 [0.614, 0.700] | 0.744 |
| Harvard-Oxford · Correlation · Linear SVM | 0.685 [0.654, 0.715] | 0.750 | 0.669 [0.619, 0.701] | 0.744 |
| Harvard-Oxford · Correlation · Logistic (L2) | 0.682 [0.651, 0.713] | 0.749 | 0.666 [0.613, 0.697] | 0.743 |
| AAL (116 regions) · Correlation · Ridge | 0.669 [0.637, 0.701] | 0.727 | 0.643 [0.606, 0.673] | 0.721 |
| Harvard-Oxford · Tangent · Linear SVM | 0.668 [0.639, 0.697] | 0.732 | 0.671 [0.632, 0.701] | 0.728 |
| AAL (116 regions) · Correlation · Linear SVM | 0.667 [0.635, 0.699] | 0.725 | 0.643 [0.608, 0.669] | 0.718 |
| AAL (116 regions) · Correlation · Logistic (L2) | 0.667 [0.633, 0.701] | 0.724 | 0.635 [0.605, 0.661] | 0.719 |
| AAL (116 regions) · Tangent · Linear SVM | 0.661 [0.630, 0.692] | 0.725 | 0.642 [0.590, 0.678] | 0.725 |
| Harvard-Oxford · Tangent · Ridge | 0.661 [0.626, 0.695] | 0.730 | 0.658 [0.615, 0.689] | 0.716 |
| AAL (116 regions) · Tangent · Ridge | 0.655 [0.619, 0.691] | 0.723 | 0.647 [0.595, 0.685] | 0.715 |
| Craddock CC200 · Partial correlation · Linear SVM | 0.650 [0.620, 0.681] | 0.705 | 0.645 [0.602, 0.679] | 0.700 |
| AAL (116 regions) · Tangent · Logistic (L2) | 0.647 [0.617, 0.676] | 0.727 | 0.612 [0.566, 0.642] | 0.720 |
| Harvard-Oxford · Tangent · Logistic (L2) | 0.643 [0.612, 0.675] | 0.733 | 0.640 [0.608, 0.667] | 0.723 |
| Craddock CC200 · Partial correlation · Ridge | 0.639 [0.608, 0.671] | 0.698 | 0.634 [0.585, 0.669] | 0.682 |
| Harvard-Oxford · Correlation · Random forest | 0.639 [0.609, 0.669] | 0.695 | 0.603 [0.579, 0.626] | 0.674 |
| Craddock CC200 · Correlation · Random forest | 0.638 [0.604, 0.673] | 0.705 | 0.632 [0.604, 0.660] | 0.709 |
| AAL (116 regions) · Correlation · Random forest | 0.635 [0.604, 0.667] | 0.685 | 0.614 [0.581, 0.639] | 0.676 |
| AAL (116 regions) · Partial correlation · Linear SVM | 0.628 [0.589, 0.666] | 0.666 | 0.608 [0.576, 0.633] | 0.645 |
| Craddock CC200 · Partial correlation · Logistic (L2) | 0.624 [0.593, 0.655] | 0.705 | 0.617 [0.559, 0.663] | 0.697 |
| Harvard-Oxford · Partial correlation · Linear SVM | 0.605 [0.565, 0.645] | 0.649 | 0.598 [0.573, 0.625] | 0.639 |
| AAL (116 regions) · Partial correlation · Ridge | 0.603 [0.565, 0.641] | 0.660 | 0.591 [0.560, 0.620] | 0.639 |
| Harvard-Oxford · Partial correlation · Ridge | 0.596 [0.562, 0.631] | 0.647 | 0.568 [0.544, 0.604] | 0.636 |
| AAL (116 regions) · Tangent · Random forest | 0.581 [0.547, 0.614] | 0.654 | 0.560 [0.538, 0.589] | 0.643 |
| Craddock CC200 · Tangent · Random forest | 0.567 [0.545, 0.588] | 0.643 | 0.536 [0.520, 0.566] | 0.628 |
| Harvard-Oxford · Tangent · Random forest | 0.562 [0.532, 0.592] | 0.647 | 0.544 [0.513, 0.571] | 0.619 |
| AAL (116 regions) · Partial correlation · Random forest | 0.540 [0.517, 0.562] | 0.594 | 0.513 [0.486, 0.546] | 0.565 |
| Craddock CC200 · Partial correlation · Random forest | 0.538 [0.516, 0.561] | 0.594 | 0.519 [0.490, 0.554] | 0.593 |
| AAL (116 regions) · Partial correlation · Logistic (L2) | 0.535 [0.501, 0.568] | 0.664 | 0.531 [0.514, 0.556] | 0.643 |
| Harvard-Oxford · Partial correlation · Random forest | 0.533 [0.506, 0.559] | 0.565 | 0.504 [0.490, 0.521] | 0.545 |
| Harvard-Oxford · Partial correlation · Logistic (L2) | 0.531 [0.499, 0.563] | 0.647 | 0.550 [0.516, 0.582] | 0.638 |


## Nuisance-only baselines

Same outer splits, logistic regression on phenotypes only. If these came close to the connectome model, the classifier could be exploiting confounds.

| model | Stratified balanced accuracy [95% CI] | LOSO balanced accuracy [95% CI] |
|---|---|---|
| Chance (majority class) | 0.500 [0.500, 0.500] | 0.500 [0.500, 0.500] |
| Head motion (mean FD) | 0.539 [0.515, 0.564] | 0.540 [0.505, 0.567] |
| Age + sex | 0.497 [0.482, 0.513] | 0.495 [0.487, 0.507] |
| Site | 0.542 [0.526, 0.559] | 0.500 [0.500, 0.500] |
| Age + sex + motion + site | 0.549 [0.524, 0.574] | 0.525 [0.500, 0.547] |


![Baselines](figures/baselines.png)

## Leave-one-site-out, by held-out site

| site | subjects | autism | balanced accuracy | accuracy | AUC |
|---|---|---|---|---|---|
| USM | 67 | 43 | 0.782 | 0.791 | 0.833 |
| NYU | 165 | 72 | 0.761 | 0.764 | 0.820 |
| CMU | 8 | 4 | 0.750 | 0.750 | 0.750 |
| YALE | 40 | 21 | 0.744 | 0.750 | 0.857 |
| STANFORD | 25 | 12 | 0.724 | 0.720 | 0.814 |
| UM | 120 | 47 | 0.706 | 0.725 | 0.809 |
| SDSU | 21 | 6 | 0.700 | 0.714 | 0.833 |
| OLIN | 28 | 14 | 0.679 | 0.679 | 0.801 |
| UCLA | 82 | 48 | 0.673 | 0.707 | 0.751 |
| PITT | 34 | 16 | 0.667 | 0.676 | 0.701 |
| SBL | 7 | 2 | 0.650 | 0.714 | 0.900 |
| LEUVEN | 56 | 26 | 0.647 | 0.661 | 0.718 |
| TRINITY | 42 | 19 | 0.603 | 0.595 | 0.661 |
| OHSU | 25 | 12 | 0.603 | 0.600 | 0.692 |
| KKI | 32 | 12 | 0.600 | 0.500 | 0.896 |
| CALTECH | 9 | 3 | 0.583 | 0.556 | 0.722 |
| MAX_MUN | 44 | 19 | 0.469 | 0.455 | 0.467 |


![Per-site accuracy](figures/loso_sites.png)

## ROC curves

![ROC](figures/roc.png)

## Permutation test

![Permutation null distribution](figures/permutation.png)

## Robustness of the best pipeline

Same stratified splits. `deconfound`: age, sex and mean FD regressed out of every connection inside each training fold. `combat`: ComBat site harmonisation fitted on the training fold (age and sex preserved).

| variant | balanced accuracy [95% CI] | AUC | folds |
|---|---|---|---|
| As in the benchmark | 0.708 [0.677, 0.739] | 0.781 | 50 |
| Age, sex and motion regressed out | 0.683 [0.655, 0.711] | 0.764 | 50 |
| ComBat site harmonisation | 0.701 [0.666, 0.736] | 0.773 | 50 |


## Interpretation

Activation patterns (Haufe et al., 2014) of the best pipeline refitted on all subjects. Positive weight = connection value higher in autism. These describe the model, not causal mechanisms. Craddock CC200 parcels are named after the AAL region they overlap most (Harvard-Oxford if none), followed by the parcel number.

![Top connections](figures/connectome.png)

![Top regions](figures/top_rois.png)

| rank | region A | region B | pattern weight | Cohen's d |
|---|---|---|---|---|
| 1 | Temporal_Sup_L #200 | Rolandic_Oper_R #185 | -0.240 | -0.357 |
| 2 | Frontal_Med_Orb_L #109 | Precuneus_L #58 | -0.236 | -0.371 |
| 3 | Calcarine_L #19 | Precuneus_R #3 | -0.213 | -0.314 |
| 4 | Thalamus_L #148 | Precuneus_L #58 | -0.210 | -0.339 |
| 5 | Cuneus_R #81 | Cingulum_Mid_R #46 | -0.210 | -0.314 |
| 6 | Olfactory_L #160 | Frontal_Inf_Orb_L #74 | 0.204 | 0.327 |
| 7 | Thalamus_L #148 | Angular_L #2 | 0.201 | 0.317 |
| 8 | Occipital_Inf_R #175 | Occipital_Inf_R #26 | -0.199 | -0.309 |
| 9 | Temporal_Sup_R #107 | Thalamus_R #18 | 0.198 | 0.300 |
| 10 | Rolandic_Oper_R #185 | Cingulum_Ant_R #22 | -0.196 | -0.306 |
| 11 | Putamen_R #178 | Putamen_L #67 | -0.194 | -0.289 |
| 12 | Thalamus_L #45 | Thalamus_R #18 | -0.192 | -0.285 |
| 13 | Occipital_Mid_L #150 | Temporal_Sup_R #107 | -0.192 | -0.312 |
| 14 | Temporal_Sup_R #66 | Thalamus_R #18 | 0.191 | 0.283 |
| 15 | Insula_R #137 | Temporal_Sup_L #4 | -0.189 | -0.276 |
| 16 | Frontal_Sup_Medial_L #91 | Cingulum_Mid_R #29 | -0.188 | -0.294 |
| 17 | Thalamus_L #45 | Calcarine_R #44 | -0.188 | -0.292 |
| 18 | Precuneus_L #58 | Cingulum_Mid_R #46 | -0.187 | -0.280 |
| 19 | Temporal_Sup_L #129 | Lingual_R #105 | -0.187 | -0.296 |
| 20 | Lingual_L #177 | Lingual_R #138 | -0.184 | -0.275 |


## Data and quality control

| step | atlas | subjects | rois | detail |
|---|---|---|---|---|
| loaded | all | 871 |  |  |
| >= 50 time points | all | 871 |  |  |
| drop ROIs empty in > 5% of subjects | cc200 | 871 | 200 | 0 ROI(s) dropped |
| exclude subjects with an empty ROI | cc200 | 856 | 200 | excluded 15 |
| drop ROIs empty in > 5% of subjects | aal | 856 | 116 | 0 ROI(s) dropped |
| exclude subjects with an empty ROI | aal | 814 | 116 | excluded 42 |
| drop ROIs empty in > 5% of subjects | ho | 814 | 110 | 1 ROI(s) dropped (labels: 3455) |
| exclude subjects with an empty ROI | ho | 805 | 110 | excluded 9 |
| final | all | 805 |  | 376 autism, 429 control, 17 sites |


| measure | autism | control | p |
|---|---|---|---|
| Subjects | 376 | 429 |  |
| Age, years | 16.5 ± 7.5 (n=376) | 16.2 ± 6.5 (n=429) | 0.545 |
| Female, n (%) | 52 (13.8%) | 84 (19.6%) | 0.038 |
| Full-scale IQ | 105.4 ± 17.2 (n=356) | 111.0 ± 12.1 (n=405) | < 0.001 |
| Mean framewise displacement, mm | 0.125 ± 0.146 (n=376) | 0.093 ± 0.084 (n=429) | < 0.001 |


## Software

| package | version |
|---|---|
| python | 3.13.0 |
| platform | Linux x86_64 |
| numpy | 2.5.1 |
| scipy | 1.18.0 |
| pandas | 3.0.5 |
| sklearn | 1.8.0 |
| nilearn | 0.14.1 |
| nibabel | 5.5.0 |
| matplotlib | 3.11.1 |
| joblib | 1.5.3 |
| yaml | 6.0.3 |

