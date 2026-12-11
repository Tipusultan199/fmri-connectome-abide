# Autism vs. typical development from resting-state fMRI connectomes (ABIDE I)

[![CI](https://github.com/Tipusultan199/fmri-connectome-abide/actions/workflows/ci.yml/badge.svg)](https://github.com/Tipusultan199/fmri-connectome-abide/actions/workflows/ci.yml)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

A reproducible, leakage-aware benchmark of functional-connectivity classifiers on the
[ABIDE I Preprocessed](https://preprocessed-connectomes-project.github.io/abide/) release: 871
quality-checked participants (autism and typically developing controls) scanned at 17
institutions. It compares **36 pipelines** (3 brain atlases × 3 connectivity measures × 4
classifiers) under nested cross-validation and under **leave-one-site-out** validation. Each
result is then checked against nuisance-only baselines, a label-permutation test and site
harmonisation.

The question is not only *how accurate* a connectome classifier is, but whether that accuracy
survives the classic pitfalls of multi-site neuroimaging: data leakage, scanner/site effects and
head motion.

## Results

<!-- RESULTS:START -->

- **Data:** ABIDE I Preprocessed (C-PAC, band-pass filtered, no GSR, quality-checked): 805 subjects (376 autism, 429 control) from 17 sites after QC
- **Best pipeline** (highest mean balanced accuracy under stratified k-fold CV): **Craddock CC200 · Tangent · Linear SVM**
- **Stratified k-fold CV:** balanced accuracy 0.708 [0.677, 0.739], accuracy 0.707, AUC 0.781, sensitivity 0.711, specificity 0.705
- **Leave-one-site-out:** balanced accuracy 0.695 [0.635, 0.730], accuracy 0.693, AUC 0.772, sensitivity 0.718, specificity 0.671
- **Permutation test** (1000 label permutations within site; first repeat of stratified 10-fold CV): observed balanced accuracy 0.703 vs. null mean 0.512, p = 0.001 (the smallest possible with 1000 permutations)
- **Nuisance-only reference** (age + sex + head motion + site, stratified CV): balanced accuracy 0.549 [0.524, 0.574]

![Benchmark](results/default/figures/benchmark.png)

Top pipelines:

| pipeline | Stratified balanced accuracy [95% CI] | Stratified AUC | LOSO balanced accuracy [95% CI] | LOSO AUC |
|---|---|---|---|---|
| Craddock CC200 · Tangent · Linear SVM | 0.708 [0.677, 0.739] | 0.781 | 0.695 [0.635, 0.730] | 0.772 |
| Craddock CC200 · Tangent · Ridge | 0.704 [0.671, 0.738] | 0.779 | 0.692 [0.638, 0.722] | 0.769 |
| Craddock CC200 · Tangent · Logistic (L2) | 0.703 [0.670, 0.736] | 0.781 | 0.689 [0.630, 0.723] | 0.772 |
| Craddock CC200 · Correlation · Ridge | 0.702 [0.670, 0.733] | 0.770 | 0.679 [0.644, 0.709] | 0.762 |
| Craddock CC200 · Correlation · Logistic (L2) | 0.699 [0.668, 0.730] | 0.766 | 0.681 [0.638, 0.716] | 0.761 |


Full results, baselines, per-site accuracy, robustness checks and interpretation: [results/default/RESULTS.md](results/default/RESULTS.md)

<!-- RESULTS:END -->

**What this shows.** The best model separates autistic participants from controls with about
70% balanced accuracy and keeps that level on scanning sites it never saw in training. Models
given only age, sex, head motion or site reach at most 0.55, none of 1000 within-site label
permutations matched the real score, and the accuracy holds after ComBat site harmonisation
(0.701) and after regressing out age, sex and motion (0.683). The leading pipelines follow the
recommendations of the large benchmark by Dadi et al. (2019): functionally defined regions
(CC200), tangent-space connectivity and ℓ2-regularised linear classifiers. Partial correlation
and random forests do worst.

Of the model's 20 most informative connections, 16 are weaker in autism, 11 of them between the
left and right hemispheres. This matches the cortico-cortical and interhemispheric
under-connectivity reported for ABIDE (Di Martino et al., 2014). Three of the four stronger
connections link the thalamus to temporal or parietal cortex, as in the subcortical–cortical
over-connectivity described by Cerliani et al. (2015).

For context, published site-aware results on the full ABIDE I sample are typically around
0.65–0.70 accuracy (e.g. Abraham et al., 2017; Heinsfeld et al., 2018), so this run sits at the
upper end of that range. Much higher numbers usually come from small single-site subsets or from
leakage between training and test data.

## Highlights

- **End to end, one command per step:** download and cache, quality control, connectome
  features, nested CV, statistics, figures and a Markdown report.
- **No information leakage:** every fitted step (tangent-space reference, scaling, confound
  regression, ComBat, hyper-parameters) is learned on the training fold only.
- **Site-aware validation:** leave-one-site-out across 17 institutions, a site-only baseline,
  and ComBat harmonisation (empirical Bayes, implemented and unit-tested here).
- **Honest uncertainty:** corrected resampled-t intervals for repeated CV (Nadeau & Bengio,
  2003), a site-level bootstrap for leave-one-site-out, and within-site permutation tests.
- **Interpretable:** Haufe activation patterns of the best model, mapped to named brain regions
  and drawn on a glass brain.
- **Engineering:** typed YAML configs that reject unknown keys, unit and end-to-end tests, CI,
  pinned dependencies, SLURM scripts and resumable stages.

## Pipeline

```mermaid
flowchart LR
    A["ABIDE I Preprocessed<br/>C-PAC · band-pass · no GSR<br/>quality-checked"] --> B["ROI time series<br/>CC200 · AAL · Harvard-Oxford"]
    B --> C["Quality control<br/>scan length · empty ROIs"]
    C --> D{"Outer split<br/>stratified 10-fold × 5<br/>leave-one-site-out"}
    D -->|training fold| E["Connectome<br/>correlation · partial · tangent"]
    E --> F["Classifier + inner CV<br/>logistic · SVM · ridge · RF"]
    F -->|held-out fold| G["Metrics<br/>with 95% CIs"]
    G --> H["Baselines · permutations<br/>ComBat · interpretation"]
```

## Methods in brief

| Step | Choice |
|---|---|
| Data | ABIDE I Preprocessed (PCP), C-PAC pipeline, band-pass filtered, no global signal regression, participants who passed all PCP quality raters |
| Quality control | ≥ 50 volumes and finite values; ROIs empty in > 5% of participants dropped; participants with any remaining empty ROI excluded (same set for every atlas) |
| Atlases | Craddock CC200 (200 regions), AAL (116), Harvard-Oxford (111; one region dropped by QC) |
| Connectivity | Ledoit-Wolf covariance of z-scored signals → correlation, partial correlation, or tangent space (Varoquaux et al., 2010); lower triangle as features |
| Classifiers | L2 logistic regression, linear SVM (C by inner 5-fold CV, ROC AUC), ridge (α by efficient leave-one-out), random forest (500 trees) |
| Validation | Repeated stratified 10-fold CV (5 repeats, strata = site × diagnosis); leave-one-site-out over 17 institutions (UM_1/UM_2, LEUVEN_1/2, UCLA_1/2 merged) |
| Metrics | Balanced accuracy (primary), accuracy, ROC AUC, sensitivity, specificity |
| Controls | Nuisance-only baselines (motion, age + sex, site, all); 1000 within-site label permutations; cross-validated confound regression; ComBat |
| Interpretation | Activation patterns (Haufe et al., 2014) and Cohen's d per connection; region strength; glass brain |

Details and the reasoning behind each choice: [docs/METHODS.md](docs/METHODS.md).

### Leakage and confound controls

| Pitfall | How it is handled |
|---|---|
| Tangent reference computed on all participants | Group reference fitted inside each training fold |
| Hyper-parameters tuned on the test fold | Nested CV: inner CV within each training fold |
| Scaling, confound regression or harmonisation fitted on all data | Fitted on the training fold, then applied unchanged to the test fold |
| The model recognises the scanner rather than the diagnosis | Leave-one-site-out, a site-only baseline, ComBat harmonisation |
| Head motion differs between groups | Motion-only baseline; motion regressed out inside each fold |
| Over-narrow confidence intervals from overlapping training sets | Corrected resampled t-interval; site-level bootstrap |
| Choosing the best of 36 pipelines on the same data | Full leaderboard reported; fixed selection rule; listed as a limitation |

## Quick start

Synthetic data, no download, about a minute:

```bash
git clone https://github.com/Tipusultan199/fmri-connectome-abide.git
cd fmri-connectome-abide
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt && pip install -e ".[dev]"
pytest                                               # unit and end-to-end tests
abide-connectome run --config configs/smoke.yaml     # every stage on synthetic data
```

Real data (about 1 GB is downloaded once into `data/`):

```bash
abide-connectome prepare --config configs/default.yaml                # download and cache
abide-connectome run --config configs/quick.yaml                      # reduced grid, minutes
abide-connectome run --config configs/default.yaml --update-readme    # full benchmark, ~1 h on 32 CPUs
abide-connectome report --config configs/default.yaml                 # rebuild figures only
```

The full benchmark is meant for a cluster: [docs/HPC.md](docs/HPC.md) has ready-made SLURM
scripts. Every experiment is one YAML file in [configs/](configs/), and
`--stages benchmark baselines permutation robustness interpret report` runs any subset,
reusing earlier outputs.

## Outputs

```text
results/<run>/
├── RESULTS.md         full report: every table and figure below
├── figures/           benchmark, baselines, per-site accuracy, ROC, permutation null,
│                      top regions, glass-brain connections
├── tables/            the numbers behind every figure (CSV and Markdown)
├── raw/               fold-level metrics, predictions and splits (not committed)
├── config_used.json   the exact configuration
└── run_info.json      package versions, git commit, best pipeline
```

## Repository layout

```text
src/abide_connectome/
├── config.py       typed YAML configuration
├── data.py         ABIDE download and cache, synthetic data, quality control
├── atlases.py      region names and MNI coordinates of the PCP atlases
├── connectome.py   connectivity features, fitted per training fold
├── models.py       classifiers and nested hyper-parameter search
├── harmonize.py    ComBat and cross-validated confound regression
├── evaluation.py   splits, benchmark, metrics and intervals, baselines, permutations
├── interpret.py    activation patterns and effect sizes
├── plotting.py     figures
├── reporting.py    tables, RESULTS.md and this README's results block
├── pipeline.py     stages and orchestration
└── cli.py          command line
configs/            smoke (synthetic), quick and default (full) experiments
hpc/                environment setup, data download and SLURM job scripts
tests/              unit and end-to-end tests (synthetic data only)
docs/               methods and cluster guide
```

## Limitations

- ABIDE is heterogeneous (17 institutions, ages 6–64, mostly male participants) and autism is
  heterogeneous; connectome classifiers on ABIDE are modestly accurate and are **not a
  diagnostic test**. This is research code, not a clinical tool.
- Head motion is reduced by quality control but cannot be fully separated from diagnosis; the
  motion baseline and the deconfounded model measure this risk rather than remove it.
- One preprocessing route (C-PAC, band-pass, no GSR). Results depend on preprocessing and atlas
  choices (see Dadi et al., 2019).
- The best pipeline is the best of 36 evaluated on the same data, so its own score is slightly
  optimistic; its permutation test is conditional on that choice.

## Data, licences and acknowledgements

This repository contains **no ABIDE data**. `abide-connectome prepare` downloads ROI time series
and phenotypes from the Preprocessed Connectomes Project's public bucket with
[nilearn](https://nilearn.github.io/). ABIDE data are shared by the ABIDE consortium under the
INDI terms (Creative Commons BY-NC-SA). Please acknowledge ABIDE (Di Martino et al., 2014) and the
PCP (Craddock et al., 2013) when you use them. The code is MIT-licensed.

## References

- Abraham A, et al. (2017). Deriving reproducible biomarkers from multi-site resting-state data: an autism-based example. *NeuroImage* 147, 736–745.
- Cerliani L, et al. (2015). Increased functional connectivity between subcortical and cortical resting-state networks in autism spectrum disorder. *JAMA Psychiatry* 72, 767–777.
- Craddock C, et al. (2013). The Neuro Bureau Preprocessing Initiative: open sharing of preprocessed neuroimaging data and derivatives. *Frontiers in Neuroinformatics* (Neuroinformatics 2013 abstract).
- Craddock RC, et al. (2012). A whole brain fMRI atlas generated via spatially constrained spectral clustering. *Human Brain Mapping* 33, 1914–1928.
- Dadi K, et al. (2019). Benchmarking functional connectome-based predictive models for resting-state fMRI. *NeuroImage* 192, 115–134.
- Di Martino A, et al. (2014). The autism brain imaging data exchange: towards a large-scale evaluation of the intrinsic brain architecture in autism. *Molecular Psychiatry* 19, 659–667.
- Fortin J-P, et al. (2018). Harmonization of cortical thickness measurements across scanners and sites. *NeuroImage* 167, 104–120.
- Haufe S, et al. (2014). On the interpretation of weight vectors of linear models in multivariate neuroimaging. *NeuroImage* 87, 96–110.
- Heinsfeld AS, et al. (2018). Identification of autism spectrum disorder using deep learning and the ABIDE dataset. *NeuroImage: Clinical* 17, 16–23.
- Johnson WE, Li C, Rabinovic A (2007). Adjusting batch effects in microarray expression data using empirical Bayes methods. *Biostatistics* 8, 118–127.
- Nadeau C, Bengio Y (2003). Inference for the generalization error. *Machine Learning* 52, 239–281.
- Snoek L, Miletić S, Scholte HS (2019). How to control for confounds in decoding analyses of neuroimaging data. *NeuroImage* 184, 741–760.
- Varoquaux G, et al. (2010). Detection of brain functional-connectivity difference in post-stroke patients using group-level covariance modeling. *MICCAI 2010*, 200–208.

---

Author: Tipu Sultan ([website](https://tipusultan199.github.io))
