"""对齐日尺度气象、观测和 PBM，按目标日划分与惰性组窗。"""
from dataclasses import dataclass
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from MoE_config import DRIVERS, PROCESSES
from MoE_pbm import load_parameter_book, provider, replay

COLUMNS = ("station_id", "date", *DRIVERS, "runoff")
DAYLIGHT_COLUMN = "day_length_fraction"


@dataclass
class StationSeries:
    station_id: str
    dates: np.ndarray
    drivers: torch.Tensor
    runoff: torch.Tensor
    fluxes: torch.Tensor
    water_inputs: torch.Tensor
    storage: torch.Tensor
    storage_change: torch.Tensor


class DailyData:
    def __init__(self, cfg, *, include_test=False):
        self.cfg = cfg
        self.train_start, self.train_end, self.validation_end, self.test_end = (
            pd.Timestamp(value).normalize()
            for value in (cfg.train_start, cfg.train_end, cfg.validation_end, cfg.test_end)
        )
        if not self.train_start <= self.train_end < self.validation_end < self.test_end:
            raise ValueError("Expected train_start <= train_end < validation_end < test_end")
        through = self.test_end if include_test else self.validation_end
        columns = (*COLUMNS, DAYLIGHT_COLUMN) if cfg.uses_pbm and cfg.pbm_provider is None else COLUMNS
        if cfg.data_path.suffix.lower() == ".parquet":
            frame = pd.read_parquet(cfg.data_path, columns=list(columns))
        elif cfg.data_path.suffix.lower() == ".csv":
            frame = pd.read_csv(cfg.data_path, usecols=columns, dtype={"station_id": "string"})
        else:
            raise ValueError("data_path must refer to CSV or Parquet")
        frame["date"] = pd.to_datetime(frame["date"], errors="raise").dt.normalize()
        if frame["date"].isna().any() or frame["date"].dt.tz is not None:
            raise ValueError("Use complete dates without time-zone offsets")
        frame = frame.loc[frame["date"] <= through, list(columns)].copy()
        frame["station_id"] = frame["station_id"].astype("string").str.strip()
        if frame.empty or frame["station_id"].isna().any() or frame["station_id"].eq("").any():
            raise ValueError("No input data or missing station identifier")
        frame = frame.sort_values(["station_id", "date"], ignore_index=True)
        frozen = frame.loc[frame["date"] <= self.validation_end]
        self.input_fingerprint = hashlib.sha256(
            pd.util.hash_pandas_object(frozen, index=False).to_numpy().tobytes()
        ).hexdigest()
        self.stations = sorted(frozen["station_id"].unique().tolist())
        if not self.stations or set(frame["station_id"]) != set(self.stations):
            raise ValueError("The test period must use the frozen training/validation station vocabulary")

        book = None
        if cfg.uses_pbm:
            book = load_parameter_book(cfg.pbm_parameters, self.train_start, self.train_end, self.stations)
        simulator = provider(cfg.pbm_provider) if cfg.uses_pbm else None
        self.series = []
        self.max_pbm_residual = 0.0
        for station_id, rows in frame.groupby("station_id", sort=True):
            dates = rows["date"].to_numpy(dtype="datetime64[D]")
            if (np.diff(dates) != np.timedelta64(1, "D")).any():
                raise ValueError(f"{station_id}: missing or duplicate daily dates")
            if dates[-1] != through.to_datetime64().astype("datetime64[D]"):
                raise ValueError(f"{station_id}: daily forcing does not reach the requested period end")
            drivers = rows.loc[:, DRIVERS].to_numpy(dtype=np.float64)
            if not np.isfinite(drivers).all() or (drivers[:, :2] < 0).any():
                raise ValueError(f"{station_id}: invalid meteorological forcing")
            runoff = rows["runoff"].to_numpy(dtype=np.float32, na_value=np.nan, copy=True)
            runoff[~np.isfinite(runoff) | (runoff < 0)] = np.nan
            if simulator is None:
                fluxes = np.zeros((len(dates), len(PROCESSES)), dtype=np.float32)
                storage = change = np.zeros(len(dates), dtype=np.float64)
            else:
                forcings = drivers
                if DAYLIGHT_COLUMN in columns:
                    daylight = rows[DAYLIGHT_COLUMN].to_numpy(dtype=np.float64)
                    forcings = np.column_stack((drivers, daylight))
                fluxes, storage, change, residual = replay(simulator, station_id, dates, forcings, book[station_id])
                self.max_pbm_residual = max(self.max_pbm_residual, residual)
            self.series.append(StationSeries(
                station_id, dates, torch.as_tensor(drivers.astype(np.float32)), torch.from_numpy(runoff),
                torch.from_numpy(fluxes), torch.from_numpy(drivers[:, :2].copy()),
                torch.from_numpy(storage), torch.from_numpy(change),
            ))

    def split(self, name):
        overtime = np.timedelta64(1, "D")
        start, end = {
            "train": (self.train_start.to_datetime64(), self.train_end.to_datetime64()),
            "validation": (self.train_end.to_datetime64() + overtime, self.validation_end.to_datetime64()),
            "test": (self.validation_end.to_datetime64() + overtime, self.test_end.to_datetime64()),
        }[name]
        return DailyWindows(self, name, start, end)


class DailyWindows(Dataset):
    def __init__(self, data, name, start, end):
        self.data = data
        self.window = data.cfg.training.window
        self.gate_smoothness = (
            name == "train" and data.cfg.variant not in {"pbm_only", "lstm", "nn_only"}
            and bool(data.cfg.training.gate_smoothness_weight)
        )
        stride = data.cfg.training.stride if name == "train" else 1
        index = []
        weights = []
        for station, series in enumerate(data.series):
            days = np.flatnonzero((series.dates >= start) & (series.dates <= end))
            if name == "train":
                days = days[days >= self.window - 1][::stride]
                days = days[np.isfinite(series.runoff.numpy()[days])]
            elif days.size and days[0] < self.window - 1:
                raise ValueError(f"{series.station_id}: incomplete context at {name} boundary")
            if days.size == 0:
                raise ValueError(f"{series.station_id}: no usable {name} targets")
            index.append(np.column_stack((np.full(days.size, station), days)))
            if name == "train":
                weights.append(np.full(days.size, 1.0 / days.size))
        self.index = np.concatenate(index)
        self.weights = np.concatenate(weights) if weights else None

    def __len__(self):
        return len(self.index)

    def __getitem__(self, item):
        station, end = self.index[item]
        series = self.data.series[station]
        sample = {
            "features": series.drivers[end + 1 - self.window:end + 1],
            "pbm_fluxes": series.fluxes[end],
            "water_inputs": series.water_inputs[end],
            "storage": series.storage[end],
            "storage_change": series.storage_change[end],
            "runoff": series.runoff[end],
            "station": station,
            "day": end,
        }
        if self.gate_smoothness:
            previous_end = max(self.window - 1, end - 1)
            sample["previous_features"] = series.drivers[previous_end + 1 - self.window:previous_end + 1]
            sample["has_previous"] = bool(end > self.window - 1)
        return sample


def write_time_audit(data, path: Path):
    lines = [
        f"stations={len(data.stations)}",
        f"train={data.train_start.date()} to {data.train_end.date()}",
        f"validation_end={data.validation_end.date()}",
        f"test_end={data.test_end.date()}",
        f"forcing={','.join(DRIVERS)}",
        "Duplicate and missing forcing days: checked per station",
        "PBM states: one continuous replay from each station's first forcing day",
        f"PBM maximum absolute daily balance residual={data.max_pbm_residual}",
        "Training target: finite nonnegative observations only",
        "Test observations: isolated from training and checkpoint selection",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
