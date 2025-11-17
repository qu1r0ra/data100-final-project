import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from src.internal.config import (
    MODELING_BOOL_COLS,
    MODELING_ENCRYPTED_COLS,
    MODELING_NOMINAL_COLS,
    MODELING_NUMERICAL_COLS,
    MODELING_ORDINAL_COLS,
    TARGET_COL,
)


def get_feature_target_split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    X = df.drop(columns=[TARGET_COL])
    y = df[TARGET_COL]
    return X, y


def build_preprocessor():
    transformers = [
        ("nominal", OneHotEncoder(handle_unknown="ignore"), MODELING_NOMINAL_COLS),
        ("numerical", StandardScaler(), MODELING_NUMERICAL_COLS),
        ("bool", "passthrough", MODELING_BOOL_COLS),
        ("encrypted", "passthrough", MODELING_ENCRYPTED_COLS),
    ]

    for col, ordered_vals in MODELING_ORDINAL_COLS.items():
        enc = OrdinalEncoder(categories=[ordered_vals])
        transformers.append((f"ord_{col}", enc, [col]))

    preprocessor = ColumnTransformer(
        transformers=transformers,
        remainder="passthrough",
    )
    return preprocessor
