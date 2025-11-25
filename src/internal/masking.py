import numpy as np
import pandas as pd

from src.internal.config import RANDOM_SEED, TARGET_COL


def mask_target(df: pd.DataFrame, missing_rate: float, random_state: int = RANDOM_SEED):
    assert 0 <= missing_rate < 1, f"missing_rate must be in [0, 1), got {missing_rate}"

    df = df.copy()
    np.random.seed(random_state)

    n = len(df)
    mask_positions = np.random.choice(n, size=int(missing_rate * n), replace=False)

    mask_bool = np.zeros(n, dtype=bool)
    mask_bool[mask_positions] = True

    df.loc[mask_bool, TARGET_COL] = np.nan

    return df, mask_bool


def mcar_mask_columns(
    df: pd.DataFrame, cols: list[str], frac: float, seed: int = RANDOM_SEED
) -> pd.DataFrame:
    """
    MCAR mask for selected columns (independent per column).

    Parameters
    ----------
    df : pd.DataFrame
    cols : list[str]
    frac : float
        Fraction of rows to mask (0.10 = mask 10%).
    seed : int
        Random seed for reproducible masking.
    """
    rng = np.random.default_rng(seed)
    df = df.copy()

    n = len(df)
    k = int(frac * n)

    if k == 0:
        return df

    idx = np.arange(n)

    for c in cols:
        mask_idx = rng.choice(idx, size=k, replace=False)
        df.loc[mask_idx, c] = np.nan

    return df
