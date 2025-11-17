# data100-final-project <!-- omit from toc -->

![title][title-image]

<!-- Refer to https://shields.io/badges for usage -->

![Year, Term, Course][badge-course] ![Python][badge-python] [![CC BY-SA 4.0][cc-by-sa-shield]][cc-by-sa]

## Table of Contents <!-- omit from toc -->

- [1. License](#1-license)
  - [1.1. Attribution](#11-attribution)
- [2. Overview](#2-overview)
- [3. Methodology](#3-methodology)
  - [Data Preparation](#data-preparation)
  - [Simulating Data Sparsity](#simulating-data-sparsity)
  - [Imputation Strategies](#imputation-strategies)
  - [Model Training](#model-training)
  - [Evaluation](#evaluation)
- [3. Reproducing our Results](#3-reproducing-our-results)
  - [3.1. Prerequisites](#31-prerequisites)
  - [3.2. Running](#32-running)
- [4. References](#4-references)
- [5. Contributions](#5-contributions)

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

This study evaluates the effects of data sparsity and imputation strategies on binary engagement prediction within the KuaiRec fully observed recommendation dataset. We focus specifically on imputing missing user–item interaction labels (“like”) under simulated sparsity conditions, and measuring how these imputations influence downstream predictive performance.

```mermaid
flowchart TD
    A[Fully Observed Dataset] --> B[Drop Leakage Columns]
    B --> C["Preprocessing<br/>One-Hot Encoding + Standardization"]
    C --> D[Mask Target like]
    D --> E1[Simple Imputer]
    D --> E2[KNN Imputer]
    D --> E3[MICE LogReg]
    D --> E4[MICE Random Forest]
    E1 --> F1[Imputed Dataset 1]
    E2 --> F2[Imputed Dataset 2]
    E3 --> F3[Imputed Dataset 3]
    E4 --> F4[Imputed Dataset 4]
    F1 --> G1[Train Logistic Regression]
    F2 --> G2[Train Logistic Regression]
    F3 --> G3[Train Logistic Regression]
    F4 --> G4[Train Logistic Regression]
    G1 --> H[Evaluate on Masked Rows]
    G2 --> H
    G3 --> H
    G4 --> H
    H --> I["Compare Imputers<br/>Accuracy, F1, ROC-AUC"]
```

## 3. Methodology

### Data Preparation

The raw interaction dataset contains user metadata, item metadata, aggregated content statistics, engineered rate features, and interaction-specific behavioral attributes. To prevent target leakage, interaction-derived variables were excluded from modeling, including `play_duration`, `watch_ratio`, and `video_duration_interaction`. The remaining fields were retained as predictive features, reflecting platform-level knowledge available even when a user has not interacted with a specific item.

Categorical variables were encoded using one-hot encoding, while numerical variables were standardized using z-score normalization. Unique identifiers (`user_id`, `video_id`) were removed due to their non-informative, high-cardinality nature.

### Simulating Data Sparsity

To model incomplete user–item interactions, we randomly masked a fixed percentage of the like column. Masking was applied only to the target variable, and all other metadata remained intact. Ground-truth values for masked rows were stored to enable evaluation of imputation accuracy.

### Imputation Strategies

Four computationally feasible imputation approaches were assessed:

1. `Mode Imputation` – A simple baseline replacing missing labels with the most frequent class.

2. `k-Nearest Neighbors (KNN)` – Imputation based on similarity in feature space using Euclidean distance.

3. `Multivariate Imputation by Chained Equations (MICE) with Logistic Regression` – A model-based iterative approach treating the binary label as the target of a logistic regression classifier during imputation.

4. `MICE with Random Forests` – A nonlinear ensemble-based variant of MICE capable of modeling complex feature interactions.

Each strategy generated a fully imputed dataset.

### Model Training

For each imputed dataset, a logistic regression classifier was trained to predict like from the feature matrix. All models used identical preprocessed inputs to ensure fair comparison.

### Evaluation

Performance was evaluated exclusively on rows originally masked, using stored ground-truth labels. Metrics included _accuracy_, _precision_, _recall_, _F1-score_, and _ROC-AUC_. This evaluation design enables comparison of imputation strategies in terms of their impact on downstream predictive accuracy.

Results across imputers and sparsity levels provide insight into the stability of each imputation method and its suitability for recommender-system evaluation under realistic sparsity conditions.

## 3. Reproducing our Results

### 3.1. Prerequisites

> [fill up]

### 3.2. Running

> [fill up]

## 4. References

> [fill up]

## 5. Contributions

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
[gitlab-cj]: https://gitlab.com/josh_abuyuan
[gitlab-josh]: https://gitlab.com/josh_abuyuan
[gitlab-louis]: https://gitlab.com/la_ardeta
[gitlab-nicole]: https://gitlab.com/claudine_mendoza
[kuairec-demo-github]: https://github.com/xiwenchao/fully_observed_demo
[kuairec-main-github]: https://github.com/chongminggao/KuaiRec
[kuairec-paper]: https://arxiv.org/abs/2202.10842
[kuairec-website]: https://kuairec.com/
[title-image]: ./readme/title.jpg
