from typing import Any

import pandas as pd


def safe_mode(x: pd.Series) -> Any:
    m = x.mode()
    return m.iloc[0] if not m.empty else x.iloc[0]
