"""逐站连续 PBM 回放。率定值和初始储量从外部读取。"""
from dataclasses import dataclass
from importlib import import_module
import json

import numpy as np
import pandas as pd
from numba import njit
from scipy.special import expit

from MoE_config import DRIVERS, PROCESSES


@dataclass(frozen=True)
class PhysicalParameters:
    snow_transition_temperature: float
    snow_transition_slope: float
    melt_temperature: float
    melt_factor: float
    melt_transition_slope: float
    soil_capacity: float
    runoff_shape: float
    et_stress: float
    et_scale: float
    percolation_rate: float
    linear_recession: float
    nonlinear_recession: float
    initial_snow: float
    initial_soil: float
    initial_groundwater: float

    def __post_init__(self):
        values = vars(self)
        if not all(np.isfinite(v) for v in values.values()):
            raise ValueError("Non-finite physical parameter")
        temperatures = {"snow_transition_temperature", "melt_temperature"}
        if any(v < 0 for name, v in values.items() if name not in temperatures):
            raise ValueError("Physical coefficients and initial storages must be nonnegative")
        if min(self.snow_transition_slope, self.melt_transition_slope, self.soil_capacity,
               self.runoff_shape, self.et_stress) <= 0:
            raise ValueError("Transition slopes, capacity, runoff shape and ET stress must be positive")
        if self.initial_soil > self.soil_capacity:
            raise ValueError("Initial soil water exceeds capacity")


@njit(cache=True)
def _simulate(precip, pet, snowfall, potential_melt, parameters):
    capacity, shape, et_stress, et_scale, percolation, linear, nonlinear, snow, soil, groundwater = parameters
    fluxes = np.empty((len(precip), len(PROCESSES)), dtype=np.float64)
    storage = np.empty(len(precip), dtype=np.float64)
    change = np.empty_like(storage)
    for day in range(len(precip)):
        previous = snow + soil + groundwater
        # 先储雪再融雪，所有出库通量受该日可用水量约束。
        snow += snowfall[day]
        melt = min(snow, potential_melt[day])
        snow -= melt
        infiltration = precip[day] - snowfall[day] + melt
        quickflow = infiltration * -np.expm1(-(soil / capacity) ** shape)
        soil += infiltration - quickflow
        overflow = max(soil - capacity, 0.0)
        soil -= overflow
        quickflow += overflow

        actual_et = min(soil, pet[day], pet[day] * et_scale * soil / (soil + et_stress))
        soil -= actual_et
        recharge = min(soil, percolation * soil)
        soil -= recharge
        groundwater += recharge
        drainage = min(groundwater, linear * groundwater + nonlinear * groundwater**2)
        groundwater -= drainage

        fluxes[day, 0] = melt
        fluxes[day, 1] = actual_et
        fluxes[day, 2] = quickflow
        fluxes[day, 3] = drainage
        storage[day] = snow + soil + groundwater
        change[day] = storage[day] - previous
    return fluxes, storage, change


def simulate_station(*, station_id, dates, forcings, parameters):
    """S2 过程的离线参考实现，返回过程通量、总储量和储量变化。"""
    p = PhysicalParameters(**parameters)
    pet, precip, temp = forcings.T
    snowfall = precip * expit(p.snow_transition_slope * (p.snow_transition_temperature - temp))
    melt = p.melt_factor * expit(p.melt_transition_slope * (temp - p.melt_temperature))
    values = (p.soil_capacity, p.runoff_shape, p.et_stress, p.et_scale, p.percolation_rate,
              p.linear_recession, p.nonlinear_recession, p.initial_snow, p.initial_soil,
              p.initial_groundwater)
    return _simulate(precip, pet, snowfall, melt, values)


def load_parameter_book(path, train_start, train_end, stations):
    book = json.loads(path.read_text(encoding="utf-8"))
    start = pd.Timestamp(book["calibration_start"])
    end = pd.Timestamp(book["calibration_end"])
    if not train_start <= start <= end <= train_end:
        raise ValueError("PBM calibration dates must lie within the neural training period")
    parameters = book["station_parameters"]
    absent = set(stations).difference(parameters)
    if absent:
        raise ValueError(f"Missing PBM parameters for {len(absent)} station(s), including {min(absent)}")
    return parameters


def provider(name):
    if name is None:
        return simulate_station
    module, attribute = name.split(":")
    simulator = getattr(import_module(module), attribute)
    if not callable(simulator):
        raise TypeError("pbm_provider must name a callable")
    return simulator


def replay(simulator, station_id, dates, forcings, parameters):
    # 按完整连续记录调用一次；窗口采样不承担物理状态初始化。
    fluxes, storage, change = simulator(
        station_id=station_id, dates=dates.copy(), forcings=forcings.copy(), parameters=parameters
    )
    fluxes, storage, change = (np.asarray(values, dtype=np.float64) for values in (fluxes, storage, change))
    if fluxes.shape != (len(dates), len(PROCESSES)) or storage.shape != dates.shape or change.shape != dates.shape:
        raise ValueError(f"{station_id}: invalid PBM result dimensions")
    if any(not np.isfinite(values).all() for values in (fluxes, storage, change)):
        raise ValueError(f"{station_id}: non-finite PBM output")
    if (fluxes < 0).any() or (storage < 0).any():
        raise ValueError(f"{station_id}: negative PBM flux or storage")
    precip = forcings[:, DRIVERS.index("precip")]
    pet = forcings[:, DRIVERS.index("pet")]
    residual = precip - fluxes[:, 1:].sum(axis=1) - change
    # 仅容纳浮点舍入，不能用训练期正则容差放行物理内核的守恒错误。
    scale = max(1.0, float(storage.max()), float(precip.max()))
    roundoff = np.finfo(np.float64).eps**0.5 * scale
    if ((fluxes[:, PROCESSES.index("et")] - pet > roundoff).any()
            or abs(residual).max() > roundoff
            or (storage[0] - change[0] < -roundoff)
            or (abs(np.diff(storage) - change[1:]) > roundoff).any()):
        raise ValueError(f"{station_id}: PBM violates water balance or storage continuity")
    return fluxes, change, float(abs(residual).max())
