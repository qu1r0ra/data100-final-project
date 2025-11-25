import numpy as np
import pandas as pd

from src.internal.config import RANDOM_SEED


def add_gaussian_noise(
    df: pd.DataFrame, cols: list[str], sigma: float, seed: int = RANDOM_SEED
) -> pd.DataFrame:
    """
    Add Gaussian noise to specified numeric columns.
    Noise ~ N(0, sigma * std(col)).

    Parameters
    ----------
    df : pd.DataFrame
    cols : list[str]
        Columns to perturb (must be numeric).
    sigma : float
        Noise multiplier (0.05 = 5% of column std).
    seed : int
        Random seed for reproducibility.
    """
    rng = np.random.default_rng(seed)
    df = df.copy()

    for c in cols:
        std = df[c].std(skipna=True)
        if std is None or np.isnan(std) or std == 0:
            continue

        noise = rng.normal(loc=0.0, scale=sigma * std, size=len(df))
        df[c] = df[c].to_numpy() + noise

    return df
