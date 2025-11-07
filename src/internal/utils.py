import pandas as pd
import numpy as np
from typing import Any


def safe_mode(x: pd.Series) -> Any:
    m = x.mode()
    return m.iloc[0] if not m.empty else x.iloc[0]
