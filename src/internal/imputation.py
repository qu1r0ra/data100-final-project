from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import IterativeImputer, SimpleImputer
from sklearn.linear_model import Ridge


def simple_imputer():
    """Baseline: mode imputation for the binary target."""
    return SimpleImputer(strategy="most_frequent")


def mice_ridge_imputer():
    """
    MICE using Ridge regression (continuous imputation).
    - Produces continuous predictions which are closer to 'true' MICE behavior.
    - Stable and fast on large datasets.
    """
    from src.internal.config import RANDOM_SEED

    ridge = Ridge(alpha=1.0, random_state=RANDOM_SEED)

    return IterativeImputer(
        estimator=ridge,
        max_iter=5,  # reasonable number of MICE cycles
        random_state=RANDOM_SEED,
        skip_complete=True,  # only impute columns that actually have missing values
        sample_posterior=False,  # deterministic for reproducibility
    )


def mice_rf_imputer():
    """
    MICE using RandomForestClassifier inside IterativeImputer.
    - Nonlinear imputer that can recover complex patterns.
    - We keep it as a classifier because RF handles the heavy lifting well.
    """
    from src.internal.config import RANDOM_SEED

    rf = RandomForestClassifier(
        n_estimators=20,  # small forest because MICE fits repeatedly
        max_depth=10,  # shallow for speed & generalization
        min_samples_leaf=10,  # smoother predictions
        bootstrap=False,  # small speed/memory win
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
