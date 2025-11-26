# data100-final-project <!-- omit from toc -->

![title][title-image]

<!-- Refer to https://shields.io/badges for usage -->

![Year, Term, Course][badge-course] ![Python][badge-python] [![CC BY-SA 4.0][cc-by-sa-shield]][cc-by-sa]

## Table of Contents <!-- omit from toc -->

- [1. License](#1-license)
  - [1.1. Attribution](#11-attribution)
- [2. Overview](#2-overview)
- [3. Methodology](#3-methodology)
  - [3.1. Data Preparation](#31-data-preparation)
  - [3.2. Target Sparsity Simulation](#32-target-sparsity-simulation)
  - [3.3. Covariate Degradation Conditions](#33-covariate-degradation-conditions)
  - [3.4. Imputation Strategies](#34-imputation-strategies)
    - [3.4.1. Baselines](#341-baselines)
    - [3.4.2. Linear MICE](#342-linear-mice)
    - [3.4.3. Nonlinear MICE](#343-nonlinear-mice)
  - [3.5. Evaluation](#35-evaluation)
    - [3.5.1. Metrics](#351-metrics)
- [4. Reproducing our Results](#4-reproducing-our-results)
  - [4.1. Prerequisites](#41-prerequisites)
  - [4.2. Running](#42-running)
- [5. References](#5-references)
- [6. Contributions](#6-contributions)

## 1. License

This project is licensed under the [Creative Commons Attribution-ShareAlike 4.0 International License][cc-by-sa].

[![CC BY-SA 4.0][cc-by-sa-shield]][cc-by-sa]

### 1.1. Attribution

This work builds upon the KuaiRec dataset and codebase:

> Gao, C., et al. (2022). "KuaiRec: A Fully-Observed Dataset and Insights for Evaluating Recommender Systems." _CIKM '22_.
>
> Paper: [arXiv.org][kuairec-paper]
>
> Website: [kuairec.com][kuairec-website]
>
> License: [CC BY-SA 4.0][cc-by-sa]

Various scripts and notebooks in this repository are reproduced or adapted from the [main repository][kuairec-main-github] and [demo repository][kuairec-demo-github] under the same license. All modifications are documented within each file.

## 2. Overview

This study examines **how data sparsity and covariate degradation affect the recovery of continuous user–item interaction signals** in the KuaiRec fully observed dataset.
Unlike prior work that collapses engagement into binary labels (e.g., “like”), we impute the continuous **`watch_ratio`**, which captures richer behavioral intensity.

We simulate missingness along two axes:

1. **Target sparsity** — masking `watch_ratio` at varying data densities (90%, 70%, 50%, 30%, 10%).
2. **Covariate degradation conditions** — applying controlled corruption to the feature space:
   - `baseline` — no perturbation
   - `M10` — 10% MCAR masking of selected covariates
   - `N05` — Gaussian noise (σ=0.05·SD) added to covariates
   - `M10N05` — both covariate masking and noise

We evaluate five imputation approaches across all densities × conditions:

- **Mean Imputation**
- **Median Imputation**
- **MICE + Ridge Regression**
- **MICE + ElasticNet**
- **MICE + HistGradientBoostingRegressor (GBM)**

(MICE–RandomForest was excluded due to an exceedingly slow runtime.)

```mermaid
flowchart TD

    A[Fully Observed Dataset: Merging User, Item, User-Item Interaction Tables] --> B[Preprocessing: Removing Leakage and Unnecessary Columns, Standardization, One-Hot Encoding, etc.]

    B --> D1[Simulate Data Density: 90%]
    B --> D2[Simulate Data Density: 70%]
    B --> D3[Simulate Data Density: 50%]
    B --> D4[Simulate Data Density: 30%]
    B --> D5[Simulate Data Density: 10%]

    D1 --> E
    D2 --> E
    D3 --> E
    D4 --> E
    D5 --> E

    E[Mask watch_ratio]

    E --> F1[Apply Condition: Baseline]
    E --> F2[Apply Condition: M10]
    E --> F3[Apply Condition: N05]
    E --> F4[Apply Condition: M10N05]

    F1 --> G
    F2 --> G
    F3 --> G
    F4 --> G

    G[Apply varying degrees of covariate masking and Gaussian noise]

    G --> H1[Impute: Mean]
    G --> H2[Impute: Median]
    G --> H3[Impute: MICE Ridge]
    G --> H4[Impute: MICE ElasticNet]
    G --> H5[Impute: MICE GBM]

    H1 --> I
    H2 --> I
    H3 --> I
    H4 --> I
    H5 --> I

    I[Fit imputer models and transform matrices] --> J[Evaluate on masked rows]

    J --> K[Compute Metrics: MAE, RMSE, R²]

    K --> L[Compare Metrics Across Densities × Conditions × Imputers]
```

## 3. Methodology

### 3.1. Data Preparation

The raw KuaiRec data includes user metadata, video metadata, engineered rate features, and aggregate statistics.

To avoid leakage, all interaction-derived fields that directly encode the target signal were removed, including:

- `play_duration`
- `watch_ratio`
- `video_duration_interaction`

The remaining metadata reflects information available to a recommender before any user engages with a video.

**Preprocessing steps:**

- One-hot encoding for categorical variables
- Standardization of numerical features (z-scores)
- Removal of identifiers (`user_id`, `video_id`)

This produces a dense feature matrix appropriate for imputation models.

### 3.2. Target Sparsity Simulation

To simulate incomplete observations, we construct datasets at densities **0.9**, **0.7**, **0.5**, **0.3**, **0.1**.

For each density:

1. Randomly select a fraction of rows.
2. Mask only their `watch_ratio` (MCAR).
3. Save a boolean mask indicating which rows were masked.
4. Preserve all other metadata.

This provides controlled missingness scenarios for benchmarking imputation performance.

### 3.3. Covariate Degradation Conditions

Beyond target sparsity, we introduce **orthogonal perturbations** to the feature matrix to test robustness:

| Condition  | Covariate Masking                       | Gaussian Noise                    | Purpose                |
| ---------- | --------------------------------------- | --------------------------------- | ---------------------- |
| `baseline` | none                                    | none                              | clean setting          |
| `M10`      | 10% MCAR masking on selected covariates | none                              | missing metadata       |
| `N05`      | none                                    | σ=0.05·SD additive Gaussian noise | measurement error      |
| `M10N05`   | both                                    | both                              | worst-case degradation |

Perturbed datasets are generated after target masking to avoid double-contamination of the evaluation labels.

### 3.4. Imputation Strategies

We evaluate five imputers chosen for speed–accuracy practicality on a large-scale dataset.

#### 3.4.1. Baselines

1. **Mean Imputation** — trivial baseline; fast but biased.
2. **Median Imputation** — robust to skew and outliers.

#### 3.4.2. Linear MICE

1. **MICE + Ridge Regression** — stable, low variance.
2. **MICE + ElasticNet** — combines L1/L2; handles correlated features well.

#### 3.4.3. Nonlinear MICE

1. **MICE + HistGradientBoostingRegressor** — expressive, scalable, strong empirical performance.
2. **MICE + RandomForestRegressor** — captures complex interactions; slowest. _(temporarily omitted due to long runtimes.)_

### 3.5. Evaluation

Evaluation is performed only on masked rows, comparing imputed values to the ground truth.

#### 3.5.1. Metrics

1. Root mean squared error (**RMSE**)
2. Mean absolute error (**MAE**)
3. Coefficient of determination (**$R^2$**)

This framework captures how different imputers degrade under extreme sparsity and noisy metadata—conditions typical in real-world recommender logging environments.

## 4. Reproducing our Results

### 4.1. Prerequisites

To reproduce our results, you will need the following installed:

1. **Git:** Used to clone this repository.

2. **Python:** We require Python 3.11.x for this project. See <https://www.python.org/downloads/> for the latest Python 3.11 release and install it.

3. **uv:** The dependency manager we used. Install it by following the instructions at <https://docs.astral.sh/uv/getting-started/installation/>.

### 4.2. Running

1. Clone the repository:

   ```bash
   git clone https://gitlab.com/data100-dev-team/data100-final-project
   ```

2. Navigate to the project root and install all required dependencies:

   ```bash
   uv sync
   ```

3. Run through the ff. notebooks in `notebooks/internal` in the order listed below:

   1. `01_Preprocessing.ipynb`
   2. `02_Imputation.ipynb`
   3. `03_Evaluation.ipynb`
   4. `04_Visualization.ipynb`

   Notes

   - When running a notebook, select `.venv` in root as the kernel.
   - More instructions can be found in each notebook.
   - You do not need to run notebooks that are not listed above as they are either experimental or deprecated.

## 5. References

- Gao, C., et al. (2022). "KuaiRec: A Fully-Observed Dataset and Insights for Evaluating Recommender Systems."

## 6. Contributions

This study was conducted by the following students of De La Salle University in partial fulfillment of the Introduction to Data Science (DATA100) class:

- Joshua Immanual Abuyuan ([@josh_abuyuan][gitlab-josh])
- Louis Angelo Ardeta ([@la_ardeta][gitlab-louis])
- Christian Joseph Bunyi ([@qu1r0ra][gitlab-cj])
- Claudine Nicole Mendoza ([@claudine_mendoza][gitlab-nicole])

<!-- Link reference definitions -->

[badge-course]: https://img.shields.io/badge/AY2526--T1-DATA100-blue
[badge-python]: https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=fff
[cc-by-sa]: https://creativecommons.org/licenses/by-sa/4.0/
[cc-by-sa-shield]: https://img.shields.io/badge/License-CC%20BY--SA%204.0-lightgrey.svg
[gitlab-cj]: https://gitlab.com/qu1r0ra
[gitlab-josh]: https://gitlab.com/josh_abuyuan
[gitlab-louis]: https://gitlab.com/la_ardeta
[gitlab-nicole]: https://gitlab.com/claudine_mendoza
[kuairec-demo-github]: https://github.com/xiwenchao/fully_observed_demo
[kuairec-main-github]: https://github.com/chongminggao/KuaiRec
[kuairec-paper]: https://arxiv.org/abs/2202.10842
[kuairec-website]: https://kuairec.com/
[title-image]: ./readme/title.png
