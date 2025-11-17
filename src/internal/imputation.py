from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import IterativeImputer, SimpleImputer
from sklearn.linear_model import LogisticRegression


def simple_imputer():
    return SimpleImputer(strategy="most_frequent")


def mice_logreg_imputer():
    """
    MICE using LogisticRegression.
    """
    from src.internal.config import RANDOM_SEED

    return IterativeImputer(
        estimator=LogisticRegression(
            max_iter=100,  # reduced for speed
            solver="saga",  # scalable + handles multinomial
            n_jobs=-1,
        ),
        max_iter=3,  # fewer MICE iterations for efficiency
        random_state=RANDOM_SEED,
        skip_complete=True,  # skips columns without missing values
    )


def mice_rf_imputer():
    """
    MICE using RandomForest.
    """
    from src.internal.config import RANDOM_SEED

    return IterativeImputer(
        estimator=RandomForestClassifier(
            n_estimators=20,  # small forest to avoid heavy compute
            max_depth=8,  # shallow trees for speed
            min_samples_leaf=5,  # faster & smoother splits
            n_jobs=-1,
            random_state=RANDOM_SEED,
        ),
        max_iter=3,
        random_state=RANDOM_SEED,
        skip_complete=True,
    )
