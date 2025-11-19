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
