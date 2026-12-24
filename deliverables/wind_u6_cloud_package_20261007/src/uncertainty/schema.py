from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd


_META = {
    "sample_id", "station", "issue_time_utc", "history_time_utc", "history_index",
    "partition", "development_role", "year", "month", "day", "day_of_year",
    "month_sin", "month_cos", "day_of_year_sin", "day_of_year_cos",
    "time_of_day_sin", "time_of_day_cos", "metar",
}


@dataclass
class FeatureSchema:
    numeric_fields: list[str]
    categorical_fields: list[str]
    numeric_center: dict[str, float]
    numeric_scale: dict[str, float]
    category_vocab: dict[str, dict[str, int]]
    metar_vocab: dict[str, int]
    circular_fields: list[str] = field(default_factory=list)

    @classmethod
    def fit(cls, history: pd.DataFrame, train_sample_ids: set[str]) -> "FeatureSchema":
        if "sample_id" not in history:
            raise ValueError("history must contain sample_id")
        train = history.loc[history["sample_id"].astype(str).isin({str(x) for x in train_sample_ids})]
        if train.empty:
            raise ValueError("no training sample rows found")
        candidates = [
            c for c in history.columns
            if c not in _META and not c.endswith("__source")
            and not c.endswith("__fit_span_minutes") and not c.startswith("qc__")
        ]
        numeric, categorical = [], []
        for field in candidates:
            parsed = pd.to_numeric(train[field], errors="coerce")
            if parsed.notna().any():
                numeric.append(field)
            else:
                categorical.append(field)
        center, scale = {}, {}
        for field in numeric:
            values = pd.to_numeric(train[field], errors="coerce").dropna().astype(float)
            med = float(values.median())
            q1, q3 = values.quantile([0.25, 0.75])
            robust = float(q3 - q1)
            if not np.isfinite(robust) or robust <= 1e-8:
                robust = float(values.std(ddof=0))
            center[field] = med
            scale[field] = robust if np.isfinite(robust) and robust > 1e-8 else 1.0
        category_vocab = {}
        for field in categorical:
            vals = sorted({str(v).strip() for v in train[field].dropna() if str(v).strip()})
            category_vocab[field] = {value: i + 2 for i, value in enumerate(vals)}
        tokens = set()
        if "metar" in train:
            for text in train["metar"].dropna().astype(str):
                tokens.update(_tokenize(text))
        return cls(
            numeric_fields=sorted(numeric), categorical_fields=sorted(categorical),
            numeric_center=center, numeric_scale=scale, category_vocab=category_vocab,
            metar_vocab={token: i + 2 for i, token in enumerate(sorted(tokens))},
            circular_fields=[name for name in ("drct","peak_wind_drct") if name in numeric],
        )

    def category_id(self, field: str, value: object) -> int:
        if value is None or pd.isna(value) or not str(value).strip():
            return 0
        return self.category_vocab.get(field, {}).get(str(value).strip(), 1)

    def token_id(self, token: str) -> int:
        return self.metar_vocab.get(token.upper(), 1)

    def encode_metar(self, text: object, max_tokens: int = 16) -> list[int]:
        if text is None or pd.isna(text):
            return [0] * max_tokens
        ids = [self.token_id(t) for t in _tokenize(str(text))[:max_tokens]]
        return ids + [0] * (max_tokens - len(ids))

    def transform_numeric(self, field: str, values: np.ndarray) -> np.ndarray:
        return (values.astype(float) - self.numeric_center[field]) / self.numeric_scale[field]

    def inverse_numeric(self, field: str, values: np.ndarray) -> np.ndarray:
        return values * self.numeric_scale[field] + self.numeric_center[field]

    def to_dict(self) -> dict:
        return asdict(self)

    def save(self, path: Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "FeatureSchema":
        return cls(**json.loads(Path(path).read_text(encoding="utf-8")))


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[A-Z0-9/+.-]+", text.upper())
