"""按补充文本 S5 的逐流域 NSE 和 KGE′ 口径计分。"""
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
