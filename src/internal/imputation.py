# ============================================================
#   IMPUTATION METHODS FOR CONTINUOUS watch_ratio
# ============================================================

from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer, SimpleImputer
from sklearn.linear_model import ElasticNet, Ridge

# ============================================================
#   BASELINES: MEAN + MEDIAN
# ============================================================


def simple_mean_imputer():
    """Fast baseline using mean imputation."""
    return SimpleImputer(strategy="mean")


def simple_median_imputer():
    """Robust baseline using median imputation."""
    return SimpleImputer(strategy="median")


# ============================================================
#   MICE + LINEAR MODELS
# ============================================================


def mice_ridge_imputer():
    """
    MICE using Ridge regression.
    - Fast, stable, works well on large datasets.
    """
    from src.internal.config import RANDOM_SEED

    ridge = Ridge(alpha=1.0, random_state=RANDOM_SEED)

    return IterativeImputer(
        estimator=ridge,
        max_iter=5,
        random_state=RANDOM_SEED,
        skip_complete=True,
        sample_posterior=False,
    )


def mice_elasticnet_imputer():
    """
    MICE using ElasticNet (L1+L2).
    - Adds sparsity + stability.
    - Good for high-dimensional tabular data.
    """
    from src.internal.config import RANDOM_SEED

    elastic = ElasticNet(
        alpha=0.1,
        l1_ratio=0.5,
        max_iter=2000,
        random_state=RANDOM_SEED,
    )

    return IterativeImputer(
        estimator=elastic,
        max_iter=5,
        random_state=RANDOM_SEED,
        skip_complete=True,
        sample_posterior=False,
    )


# ============================================================
#   MICE + TREE MODELS
# ============================================================


def mice_rf_imputer():
    """
    MICE using RandomForestRegressor.
    - Nonlinear, interaction-aware.
    - Still computationally feasible with tuned depth.
    """
    from src.internal.config import RANDOM_SEED

    rf = RandomForestRegressor(
        n_estimators=20,
        max_depth=10,
        min_samples_leaf=10,
        bootstrap=False,
        n_jobs=-1,
        random_state=RANDOM_SEED,
    )

    return IterativeImputer(
        estimator=rf,
        max_iter=5,
        random_state=RANDOM_SEED,
        skip_complete=True,
        sample_posterior=False,
    )


def mice_gbm_imputer():
    """
    MICE using HistGradientBoostingRegressor.
    - Powerful for large tabular datasets.
    - More expensive than RF but typically higher accuracy.
    - Reduced MICE iterations for feasibility.
    """
    from src.internal.config import RANDOM_SEED

    gbm = HistGradientBoostingRegressor(
        max_iter=50,
        max_depth=8,
        learning_rate=0.1,
        random_state=RANDOM_SEED,
    )

    return IterativeImputer(
        estimator=gbm,
        max_iter=3,  # GBM is heavy → reduce MICE iterations
        random_state=RANDOM_SEED,
        skip_complete=True,
        sample_posterior=False,
    )


# ============================================================
#   LEGACY (BINARY LIKE) IMPUTERS — NOW DISABLED
# ============================================================

# def simple_mode_imputer():
#     return SimpleImputer(strategy="most_frequent")

# def mice_logreg_imputer():
#     from sklearn.linear_model import LogisticRegression
#     from src.internal.config import RANDOM_SEED
#     logreg = LogisticRegression(max_iter=100, solver="saga", n_jobs=-1)
#     return IterativeImputer(
#         estimator=logreg,
#         max_iter=3,
#         random_state=RANDOM_SEED,
#         skip_complete=True,
#     )


# ============================================================
#   EXPORTED IMPUTER REGISTRY
# ============================================================

IMPUTERS = {
    "simple_mean": simple_mean_imputer(),
    "simple_median": simple_median_imputer(),
    "mice_ridge": mice_ridge_imputer(),
    "mice_elasticnet": mice_elasticnet_imputer(),
    # "mice_rf": mice_rf_imputer(),
    "mice_gbm": mice_gbm_imputer(),
}
