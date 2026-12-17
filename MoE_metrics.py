"""按补充文本 S5 的逐流域 NSE 和 KGE′ 口径计分。"""
from math import fsum

import numpy as np
import pandas as pd
import torch


def station_metrics(frame):
    rows = []
    for station, group in frame.groupby("station_id", sort=True):
        valid = group["observed"].notna()
        actual = group.loc[valid, "observed"].to_numpy(dtype=np.float64)
        predicted = group.loc[valid, "predicted"].to_numpy(dtype=np.float64)
        if not np.isfinite(predicted).all():
            raise ValueError(f"{station}: non-finite runoff prediction")
        nse = kge = rmse = bias = np.nan
        if actual.size:
            error = predicted - actual
            rmse = np.sqrt(np.mean(error**2))
            bias = np.mean(error)
            actual_std, predicted_std = actual.std(), predicted.std()
            if actual_std > 0:
                nse = 1 - np.mean(error**2) / actual_std**2
                if predicted_std > 0 and actual.mean() > 0 and predicted.mean() > 0:
                    correlation = np.corrcoef(actual, predicted)[0, 1]
                    beta = predicted.mean() / actual.mean()
                    gamma = (predicted_std / predicted.mean()) / (actual_std / actual.mean())
                    kge = 1 - np.linalg.norm([correlation - 1, beta - 1, gamma - 1])
        rows.append((station, actual.size, nse, kge, rmse, bias))
    return pd.DataFrame(rows, columns=["station_id", "valid_days", "NSE", "KGE_prime", "RMSE", "bias"])


def kge_loss(observed, predicted, station):
    """流域批内 KGE′，仅对具有观测变异的流域求平均。"""
    _, groups = torch.unique(station, return_inverse=True)
    base = torch.zeros_like(observed)
    counts = base.scatter_add(0, groups, torch.ones_like(observed)).clamp_min(1)

    def mean(values):
        return base.scatter_add(0, groups, values) / counts

    actual_mean, predicted_mean = mean(observed), mean(predicted)
    actual_delta = observed - actual_mean[groups]
    predicted_delta = predicted - predicted_mean[groups]
    actual_var, predicted_var = mean(actual_delta.square()), mean(predicted_delta.square())
    eps = torch.finfo(observed.dtype).eps
    valid = (actual_var > eps) & (actual_mean > eps)
    actual_std = actual_var.clamp_min(eps).sqrt()
    predicted_std = predicted_var.clamp_min(eps).sqrt()
    r = mean(actual_delta * predicted_delta) / (actual_std * predicted_std)
    beta = predicted_mean / actual_mean.clamp_min(eps)
    gamma = (predicted_std / predicted_mean.clamp_min(eps)) / (actual_std / actual_mean.clamp_min(eps))
    distance = torch.linalg.vector_norm(torch.stack((r - 1, beta - 1, gamma - 1)), dim=0)
    return torch.where(valid, distance, 0.0).sum() / valid.sum().clamp_min(1)


def check_water_balance(frame, *, enforce_pet_limit):
    """独立使用导出的逐日出流及期初、期末储量核算闭合。"""
    daily = pd.Series(index=frame.index, dtype=np.float64)
    summary = []
    fields = ["precipitation", "pet", "flux_et", "flux_runoff", "flux_drainage",
              "predicted", "storage_end", "storage_change"]
    for station, station_rows in frame.groupby("station_id", sort=True):
        group = station_rows.sort_values("date")
        dates = group["date"].to_numpy(dtype="datetime64[D]")
        if np.any(np.diff(dates) != np.timedelta64(1, "D")):
            raise ValueError(f"{station}: water-balance audit requires consecutive dates")
        values = group[fields].to_numpy(dtype=np.float64)
        p, pet, et, surface, baseflow, outlet, storage, change = values.T
        if not np.isfinite(values).all():
            raise ValueError(f"{station}: non-finite water-balance inputs")
        initial = storage[0] - change[0]
        previous = np.concatenate(([initial], storage[:-1]))
        actual_change = storage - previous
        residual = p - et - outlet - actual_change
        scale = np.maximum.reduce((np.ones_like(p), abs(p), abs(storage), abs(previous), abs(outlet), abs(et)))
        # 容差来自双精度舍入和通量尺度，与训练配置中的候选损失容差独立。
        roundoff = 32 * np.spacing(scale)
        if (np.any(abs(residual) > roundoff) or np.any(abs(change - actual_change) > roundoff)
                or np.any(abs(surface + baseflow - outlet) > roundoff)
                or np.any(et < 0) or (enforce_pet_limit and np.any(et - pet > roundoff))
                or np.any(surface < 0) or np.any(baseflow < 0) or np.any(storage < 0)
                or initial < -roundoff[0]):
            raise ValueError(f"{station}: daily output violates the water-balance or flux constraints")
        # 跨期用储量净差独立核算，避免仅汇总逐日残差掩盖储量接续错误。
        total_p, total_et, total_q = fsum(p), fsum(et), fsum(outlet)
        net_storage = storage[-1] - initial
        cumulative = fsum((total_p, -total_et, -total_q, -net_storage))
        if abs(cumulative) > fsum(roundoff):
            raise ValueError(f"{station}: cumulative water balance does not close")
        daily.loc[group.index] = residual
        summary.append((station, len(group), total_p, total_et, total_q, initial, storage[-1],
                        float(abs(residual).max()), cumulative, int(np.count_nonzero(et - pet > roundoff))))
    return daily, pd.DataFrame(summary, columns=[
        "station_id", "days", "precipitation_mm", "actual_et_mm", "runoff_mm", "initial_storage_mm",
        "final_storage_mm", "max_abs_daily_residual_mm", "cumulative_residual_mm", "days_et_above_pet",
    ])
