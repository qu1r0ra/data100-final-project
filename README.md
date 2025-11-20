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
  - [3.2. Simulating Data Sparsity](#32-simulating-data-sparsity)
  - [3.3. Imputation Strategies](#33-imputation-strategies)
    - [3.3.1. Baselines](#331-baselines)
    - [3.3.2. Linear MICE](#332-linear-mice)
    - [3.3.3. Nonlinear MICE](#333-nonlinear-mice)
  - [3.4. Evaluation](#34-evaluation)
    - [3.4.1. Metrics](#341-metrics)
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

This study investigates **how data sparsity affects the recovery of continuous user–item interaction signals** within the KuaiRec fully-observed dataset.

Unlike typical work focusing on binary engagement labels (e.g., deriving `like`, a binarized indicator for whether users like an item), we shift to imputing the continuous `watch_ratio`, a richer indicator for user engagement.

We simulate various sparsity levels by masking fractions of the `watch_ratio` column and compare multiple imputation methods (from simple baselines like mean and median to MICE with linear and nonlinear estimators) on their ability to reconstruct missing values.

```mermaid
flowchart TD
    A[Fully Observed Dataset] --> B[Remove Leakage Columns<br/>play_duration, etc.]
    B --> C[Preprocessing<br/>One-Hot Encoding + Standardization]
    C --> D[Mask watch_ratio at Various Densities]
    D --> E1[Mean Imputer]
    D --> E2[Median Imputer]
    D --> E3[MICE Ridge]
    D --> E4[MICE ElasticNet]
    D --> E5[MICE Random Forest]
    D --> E6[MICE Gradient Boosting]
    E1 --> F1[Imputed watch_ratio]
    E2 --> F2[Imputed watch_ratio]
    E3 --> F3[Imputed watch_ratio]
    E4 --> F4[Imputed watch_ratio]
    E5 --> F5[Imputed watch_ratio]
    E6 --> F6[Imputed watch_ratio]
    F1 --> G[Evaluate on Masked Rows]
    F2 --> G
    F3 --> G
    F4 --> G
    F5 --> G
    F6 --> G
    G --> H[Compare RMSE / MAE Across Densities]
```

## 3. Methodology

### 3.1. Data Preparation

The raw interaction logs include user metadata, item metadata, engineered rate features, and aggregated content statistics. To avoid target leakage, all interaction-derived fields that directly encode user behavior, such as:

- `play_duration`
- `watch_ratio`
- `video_duration_interaction`

were removed before training the imputers.

The remaining metadata reflects information the system would realistically know about a user and a video even without an interaction.

**Preprocessing steps:**

- One-hot encoding for categorical variables
- Standardization (z-scores) for numerical columns
- Removal of high-cardinality identifiers (`user_id`, `video_id`)

This yields a clean feature matrix suitable for imputation.

### 3.2. Simulating Data Sparsity

To study performance under incomplete observations, we generate datasets at multiple densities (e.g., 90%, 70%, 50%, 30%, 10%) by:

1. Randomly selecting a percentage of observations.
2. Masking only their `watch_ratio` values.
3. Saving a boolean mask that marks which entries were removed.
4. Preserving all other metadata.

This creates controlled scenarios for testing imputation quality.

### 3.3. Imputation Strategies

We evaluate a practical set of imputation techniques that balance statistical rigor and computational feasibility on a multi-million-row dataset.

#### 3.3.1. Baselines

1. **Mean Imputation** — Fastest, but heavily biased.
2. **Median Imputation** — More robust to skewed distributions.

#### 3.3.2. Linear MICE

1. **MICE + Ridge Regression** — Stable, low-variance, scalable.
2. **MICE + ElasticNet** — L1+L2 regularization; handles sparsity patterns well.

#### 3.3.3. Nonlinear MICE

1. **MICE + RandomForestRegressor** — Captures complex interactions; slowest.
2. **MICE + HistGradientBoostingRegressor** — Fast, expressive, highly scalable.

### 3.4. Evaluation

Evaluation is performed only on masked rows, comparing imputed values to the ground truth.

#### 3.4.1. Metrics

1. Root Mean Squared Error (**RMSE**)
2. Mean Absolute Error (**MAE**)
3. **R²**

By examining performance across sparsity levels, we identify which imputers degrade gracefully under extreme data loss and which fail.

This setup directly reflects real-world recommendation environments where missing interactions must be estimated before training any ranking model.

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
