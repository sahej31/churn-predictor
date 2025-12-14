from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple, List

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier


@dataclass
class TrainConfig:
    model: str = "rf"  # "lr" or "rf"
    random_state: int = 42


def split_columns(df: pd.DataFrame, target: str) -> Tuple[List[str], List[str]]:
    cols = [c for c in df.columns if c != target]
    num = [c for c in cols if pd.api.types.is_numeric_dtype(df[c])]
    cat = [c for c in cols if c not in num]
    return num, cat


def build_pipeline(df: pd.DataFrame, target: str, cfg: TrainConfig) -> Pipeline:
    num_cols, cat_cols = split_columns(df, target)

    pre = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
        ],
        remainder="drop",
    )

    if cfg.model == "lr":
        clf = LogisticRegression(max_iter=2000, n_jobs=None)
    else:
        clf = RandomForestClassifier(
            n_estimators=400,
            max_depth=None,
            min_samples_leaf=2,
            random_state=cfg.random_state,
            n_jobs=-1,
        )

    return Pipeline([("pre", pre), ("clf", clf)])
