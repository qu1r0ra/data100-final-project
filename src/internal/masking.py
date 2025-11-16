import numpy as np
import pandas as pd

from src.internal.config import RANDOM_SEED, TARGET_COL


def mask_target(df: pd.DataFrame, missing_rate: float, random_state: int = RANDOM_SEED):
    assert 0 <= missing_rate < 1, f"missing_rate must be in [0, 1), got {missing_rate}"

    df = df.copy()
    np.random.seed(random_state)

    mask_idx = np.random.choice(
        df.index, size=int(missing_rate * len(df)), replace=False
    )

    df.loc[mask_idx, TARGET_COL] = np.nan
    return df, mask_idx
