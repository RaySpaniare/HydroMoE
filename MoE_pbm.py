"""逐站连续六库 PBM 回放，参数、植被比例和初始储量由外部提供。

六库日步方程取自 RaySpaniare/Hydromoe-PBM 的 pbm_core.py，源码提交 9277963。
下列日步方程与逐日循环遵循原 MIT 许可。

MIT License

Copyright (c) 2026 Wenrui Yuan

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""
from importlib import import_module
import json

import numpy as np
import pandas as pd
from numba import njit
from numba.extending import register_jitable

from MoE_config import DRIVERS, PROCESSES


PARAM_NAMES = (
    "s_max", "s_wilt_frac", "k_drain", "lag_srf", "lag_int",
    "k_perc", "lag_gw", "beta_t", "gamma_t", "t_snow_thresh",
    "t_snow_range", "k_melt_day", "k_melt_base", "s_can_max", "delta_et",
)
STATE_NAMES = ("s_snow", "s_canopy", "s_soil", "s_surface", "s_gw_upper", "s_gw_lower")
OUTPUT_NAMES = STATE_NAMES + (
    "s_total", "p_snow", "p_rain", "snowmelt", "canopy_interception", "canopy_throughfall",
    "e_canopy", "e_soil", "et_total", "surface_generation", "soil_overflow", "infiltration",
    "groundwater_recharge", "q_surface", "q_interflow", "deep_percolation", "q_baseflow",
    "q_total", "balance_residual",
)


@register_jitable
def step(forcing, state, parameters, cover):
    p, t, pet, day = forcing
    snow, canopy, soil, surface, upper, lower = state
    (capacity, wilt_fraction, drain, lag_surface, lag_inter, percolation, lag_base,
     beta, gamma, snow_threshold, snow_range, melt_day, melt_base, canopy_depth,
     et_interval) = parameters

    # 降水相态和日度融雪受实际可用水量约束。
    partition = min(max((snow_threshold - t) / snow_range, 0.), 1.)
    melt_potential = max(t, 0.) * (day * melt_day + melt_base)
    p_snow = p * partition
    p_rain = p - p_snow
    snow_available = snow + p_snow
    melt = min(melt_potential, snow_available)
    snow = snow_available - melt

    canopy_capacity = canopy_depth * cover
    interception = p_rain * cover
    intercepted = canopy + interception
    wetness = min(intercepted / (canopy_capacity + (canopy_capacity == 0)), 1.)
    canopy_evap = min(pet * cover * wetness, intercepted)
    canopy = min(canopy_capacity, intercepted - canopy_evap)
    throughfall = intercepted - canopy_evap - canopy
    liquid = p_rain - interception + throughfall + melt

    # 按原过程先产流、入渗与补给，再扣除土壤蒸散。
    direct_runoff = liquid * (soil / capacity) ** beta
    potential_infiltration = liquid - direct_runoff
    infiltration = min(potential_infiltration, max(capacity - soil, 0.))
    overflow = potential_infiltration - infiltration
    surface_generation = direct_runoff + overflow
    soil = soil + infiltration
    recharge = soil * drain
    soil = soil - recharge
    wilt = capacity * wilt_fraction
    et_factor = min(max((soil - wilt) / ((capacity - wilt) * et_interval), 0.), 1.)
    soil_evap = min(soil, (pet - canopy_evap) * gamma * et_factor)
    soil = soil - soil_evap

    available_surface = surface + surface_generation
    q_surface = available_surface * (1. / (1. + lag_surface))
    surface = available_surface - q_surface
    available_upper = upper + recharge
    q_inter = available_upper / (1. + lag_inter)
    deep = min(available_upper * percolation, available_upper - q_inter)
    upper = available_upper - q_inter - deep
    available_lower = lower + deep
    q_base = available_lower * (1. / (1. + lag_base))
    lower = available_lower - q_base

    q = q_surface + q_inter + q_base
    et = canopy_evap + soil_evap
    total = snow + canopy + soil + surface + upper + lower
    residual = p - q - et - (total - sum(state))
    return (snow, canopy, soil, surface, upper, lower, total, p_snow, p_rain, melt,
            interception, throughfall, canopy_evap, soil_evap, et, surface_generation,
            overflow, infiltration, recharge, q_surface, q_inter, deep, q_base, q, residual)


def _series(forcing, parameters, cover, state):
    result = np.empty((len(forcing), len(OUTPUT_NAMES)), dtype=np.float64)
    for day in range(len(forcing)):
        daily = step(forcing[day], state, parameters, cover)
        result[day] = daily
        state = daily[:6]
    return result


_series_numba = njit(cache=True)(_series)


def simulate_station(*, station_id, dates, forcings, parameters):
    """运行原版六库方程并适配 HydroMoE 的通量和储量接口。"""
    values = np.asarray([parameters[name] for name in PARAM_NAMES], dtype=np.float64)
    initial = tuple(map(float, parameters["initial_storage"]))
    cover = float(parameters["canopy_fraction"])
    if not np.isfinite(values).all() or len(initial) != len(STATE_NAMES) or not np.isfinite(initial).all():
        raise ValueError(f"{station_id}: invalid six-store parameters or initial storage")
    if min(initial) < 0 or not 0 <= cover <= 1 or initial[2] > values[0]:
        raise ValueError(f"{station_id}: invalid initial storage or canopy fraction")
    (capacity, wilt, drain, surface_lag, interflow_lag, percolation, baseflow_lag,
     beta, gamma, _, snow_range, melt_day, melt_base, canopy_depth, et_interval) = values
    if (min(capacity, interflow_lag, baseflow_lag, beta, gamma, snow_range, et_interval) <= 0
            or min(surface_lag, melt_day, melt_base, canopy_depth) < 0
            or not (0 <= wilt < 1 and 0 <= drain <= 1 and 0 <= percolation <= 1)):
        raise ValueError(f"{station_id}: invalid six-store parameter domain")
    if forcings.shape != (len(dates), 4):
        raise ValueError(f"{station_id}: expected PET, precipitation, temperature and daylight fraction")
    pet, precip, temp, daylight = forcings.T
    if (not np.isfinite(forcings).all() or (pet < 0).any() or (precip < 0).any()
            or ((daylight < 0) | (daylight > 1)).any()):
        raise ValueError(f"{station_id}: invalid six-store forcing values")
    result = _series_numba(np.column_stack((precip, temp, pet, daylight)), values, cover, initial)
    columns = dict(zip(OUTPUT_NAMES, result.T))
    storage = columns["s_total"]
    fluxes = np.column_stack((
        columns["snowmelt"], columns["et_total"], columns["q_surface"],
        columns["q_interflow"] + columns["q_baseflow"],
    ))
    return fluxes, storage, np.diff(storage, prepend=sum(initial))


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
    residual = precip - fluxes[:, 1:].sum(axis=1) - change
    # 仅容纳浮点舍入，不能用训练期正则容差放行物理内核的守恒错误。
    previous = np.concatenate(([storage[0] - change[0]], storage[:-1]))
    scale = np.maximum.reduce((np.ones_like(precip), storage, abs(previous), precip, fluxes[:, 1:].sum(axis=1)))
    roundoff = 32 * np.spacing(scale)
    if (np.any(abs(residual) > roundoff) or previous[0] < -roundoff[0]
            or np.any(abs(storage - previous - change) > roundoff)):
        raise ValueError(f"{station_id}: PBM violates water balance or storage continuity")
    return fluxes, storage, change, float(abs(residual).max())
