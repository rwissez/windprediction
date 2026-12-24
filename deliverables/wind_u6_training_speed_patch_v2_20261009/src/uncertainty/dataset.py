from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from .schema import FeatureSchema
from .types import WindBatch


CALENDAR_COLUMNS = [
    "year", "month", "day", "day_of_year", "month_sin", "month_cos",
    "day_of_year_sin", "day_of_year_cos", "time_of_day_sin", "time_of_day_cos",
]


def load_daily_index(input_dir: Path, roles: set[str] | None = None) -> pd.DataFrame:
    frame = pd.read_csv(Path(input_dir) / "daily_samples.csv")
    if "eligible" in frame:
        eligible = frame["eligible"].astype(str).str.lower().isin({"true", "1"})
        frame = frame.loc[eligible]
    if roles is not None:
        frame = frame.loc[frame["development_role"].astype(str).isin(roles)]
    return frame.sort_values(["issue_time_utc", "sample_id"]).reset_index(drop=True)


class WindDailyDataset(Dataset):
    def __init__(
        self,
        input_dir: Path,
        schema: FeatureSchema,
        index: pd.DataFrame | None = None,
        *,
        history: pd.DataFrame | None = None,
        targets: pd.DataFrame | None = None,
    ):
        self.input_dir = Path(input_dir)
        self.schema = schema
        self.index = load_daily_index(input_dir) if index is None else index.reset_index(drop=True)
        self.history = history if history is not None else pd.read_csv(
            self.input_dir / "history_inputs.csv", low_memory=False
        )
        self.targets = targets if targets is not None else pd.read_csv(
            self.input_dir / "future_targets.csv", low_memory=False
        )
        self._history_positions = {
            str(sample_id): np.asarray(positions, dtype=np.int64)
            for sample_id, positions in self.history.groupby(
                self.history["sample_id"].astype(str), sort=False
            ).indices.items()
        }
        self._target_positions = {
            str(sample_id): np.asarray(positions, dtype=np.int64)
            for sample_id, positions in self.targets.groupby(
                self.targets["sample_id"].astype(str), sort=False
            ).indices.items()
        }
        self._item_cache: dict[int, WindBatch] = {}

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, idx: int) -> WindBatch:
        idx = int(idx)
        if idx in self._item_cache:
            return self._item_cache[idx]
        record = self.index.iloc[idx]
        sid = str(record["sample_id"])
        if sid not in self._history_positions or sid not in self._target_positions:
            raise ValueError(f"sample {sid} is missing history or target rows")
        history = self.history.iloc[self._history_positions[sid]].copy()
        target = self.targets.iloc[self._target_positions[sid]].copy()
        history = history.sort_values("history_index")
        target = target.sort_values("lead")
        if len(history) != 72 or len(target) != 72:
            raise ValueError(f"sample {sid} must contain exactly 72 history and target rows")
        if history["history_index"].tolist() != list(range(1, 73)) or target["lead"].tolist() != list(range(1, 73)):
            raise ValueError(f"sample {sid} has unordered or duplicate grid points")

        numeric_values, numeric_masks, observed_masks, quality, ages, circular_values = [], [], [], [], [], []
        for field in self.schema.numeric_fields:
            raw = pd.to_numeric(history.get(field), errors="coerce").to_numpy(dtype=float)
            mask = np.isfinite(raw)
            source = history.get(f"{field}__source", pd.Series("observed", index=history.index)).astype(str)
            observed_qc = history.get(f"qc__observed__{field}", source.eq("observed")).astype(bool).to_numpy()
            invalid_qc = history.get(f"qc__invalid__{field}", pd.Series(False,index=history.index)).astype(bool).to_numpy()
            observed = mask & source.eq("observed").to_numpy() & observed_qc & ~invalid_qc
            age = pd.to_numeric(history.get(f"qc__age_minutes__{field}", history.get(f"{field}__fit_span_minutes", 0.0)), errors="coerce")
            if np.isscalar(age): age=np.full(72,age,dtype=float)
            age=np.nan_to_num(np.asarray(age,dtype=float),nan=60.0,posinf=60.0,neginf=60.0)
            scaled = np.zeros(72, dtype=np.float32)
            scaled[mask] = self.schema.transform_numeric(field, raw[mask]).astype(np.float32)
            numeric_values.append(scaled)
            numeric_masks.append(mask)
            observed_masks.append(observed)
            base_quality=np.where(observed,1.0,np.where(mask,0.5,0.0))*np.exp(-np.maximum(age,0)/60.0)
            quality.append(np.where(invalid_qc,0.0,base_quality)); ages.append(np.clip(age/60.0,0,24))
            if field in self.schema.circular_fields:
                radians=np.deg2rad(np.nan_to_num(raw,nan=0.0))
                circular_values.extend([np.where(mask,np.sin(radians),0.0),np.where(mask,np.cos(radians),0.0)])
        numeric = np.stack(numeric_values, axis=-1) if numeric_values else np.zeros((72, 0), np.float32)
        numeric_mask = np.stack(numeric_masks, axis=-1) if numeric_masks else np.zeros((72, 0), bool)
        if not numeric_mask.any():
            raise ValueError(f"sample {sid}: all history fields are missing")

        categorical = np.zeros((72, len(self.schema.categorical_fields)), dtype=np.int64)
        for j, field in enumerate(self.schema.categorical_fields):
            values = history.get(field, pd.Series(np.nan, index=history.index))
            categorical[:, j] = [self.schema.category_id(field, value) for value in values]
        metar = history.get("metar", pd.Series(np.nan, index=history.index))
        metar_tokens = np.asarray([self.schema.encode_metar(value) for value in metar], dtype=np.int64)
        category_present = (categorical > 0).any(axis=-1) if categorical.shape[-1] else np.zeros(72, bool)
        token_mask = numeric_mask.any(axis=-1) | category_present | (metar_tokens > 0).any(axis=-1)

        y = pd.to_numeric(target["wind_speed_knots"], errors="coerce").to_numpy(dtype=float)
        weight = pd.to_numeric(target.get("target_weight", 1.0), errors="coerce").fillna(0).to_numpy(dtype=float)
        ymask = np.isfinite(y) & (weight > 0)
        y = np.nan_to_num(y, nan=0.0).astype(np.float32)
        cal_h = _calendar(history)
        cal_f = _calendar(target)
        issue = str(record["issue_time_utc"])
        item = WindBatch(
            sample_ids=[sid], issue_times=[issue], numeric=torch.from_numpy(numeric).unsqueeze(0),
            numeric_mask=torch.from_numpy(numeric_mask).unsqueeze(0),
            observed_mask=torch.from_numpy(np.stack(observed_masks, -1)).unsqueeze(0),
            quality=torch.from_numpy(np.stack(quality, -1).astype(np.float32)).unsqueeze(0),
            calendar_history=torch.from_numpy(cal_h).unsqueeze(0),
            calendar_future=torch.from_numpy(cal_f).unsqueeze(0),
            categorical=torch.from_numpy(categorical).unsqueeze(0),
            metar_tokens=torch.from_numpy(metar_tokens).unsqueeze(0),
            target=torch.from_numpy(y).unsqueeze(0), target_mask=torch.from_numpy(ymask).unsqueeze(0),
            target_weight=torch.from_numpy(weight.astype(np.float32)).unsqueeze(0),
            token_mask=torch.from_numpy(token_mask).unsqueeze(0),
            metadata={"numeric_fields": self.schema.numeric_fields,
                      "history_times": [history["history_time_utc"].astype(str).tolist()],
                      "target_times": [target["target_time_utc"].astype(str).tolist()]},
            age=torch.from_numpy(np.stack(ages,-1).astype(np.float32)).unsqueeze(0),
            circular=torch.from_numpy(np.stack(circular_values,-1).astype(np.float32) if circular_values else np.zeros((72,0),np.float32)).unsqueeze(0),
        )
        self._item_cache[idx] = item
        return item


def _calendar(frame: pd.DataFrame) -> np.ndarray:
    cols = []
    for name in CALENDAR_COLUMNS:
        values = pd.to_numeric(frame.get(name, 0.0), errors="coerce")
        if np.isscalar(values):
            values = np.full(len(frame), values)
        cols.append(np.nan_to_num(np.asarray(values, dtype=np.float32)))
    return np.stack(cols, axis=-1)


def collate_wind_batches(items: list[WindBatch]) -> WindBatch:
    if not items:
        raise ValueError("cannot collate an empty batch")
    tensor_names = [name for name, value in items[0].__dict__.items() if isinstance(value, torch.Tensor)]
    values = {name: torch.cat([getattr(item, name) for item in items], dim=0) for name in tensor_names}
    values["sample_ids"] = [x for item in items for x in item.sample_ids]
    values["issue_times"] = [x for item in items for x in item.issue_times]
    values["metadata"] = {
        "numeric_fields": items[0].metadata.get("numeric_fields", []) if items[0].metadata else [],
        "history_times": [x for item in items for x in (item.metadata or {}).get("history_times", [])],
        "target_times": [x for item in items for x in (item.metadata or {}).get("target_times", [])],
    }
    if items[0].age is None:
        values["age"] = None
    if items[0].circular is None:
        values["circular"] = None
    return WindBatch(**values)
