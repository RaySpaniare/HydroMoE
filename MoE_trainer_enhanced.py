"""训练、硬件测速、严格检查点恢复及按日期导出指标。"""
from dataclasses import asdict
import hashlib
import inspect
import json
from pathlib import Path
import random
import time

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, WeightedRandomSampler

from MoE_config import PROCESSES, REGIMES
from MoE_hybrid_model import create_model
from MoE_metrics import kge_loss, station_metrics
from MoE_pbm import provider


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def protocol_signature(data):
    cfg = data.cfg
    digest = hashlib.sha256()
    settings = asdict(cfg)
    for name in ("data_path", "output_dir", "pbm_parameters"):
        settings.pop(name)
    digest.update(json.dumps(settings, sort_keys=True).encode())
    digest.update(data.input_fingerprint.encode())
    for source in sorted(Path(__file__).resolve().parent.glob("MoE_*.py")):
        digest.update(source.name.encode())
        digest.update(source.read_text(encoding="utf-8").encode())
    if cfg.uses_pbm:
        digest.update(cfg.pbm_parameters.read_bytes())
        source = inspect.getsourcefile(provider(cfg.pbm_provider))
        if source is not None:
            digest.update(Path(source).read_bytes())
    return digest.hexdigest()


def move_batch(batch, device):
    return {key: value.to(device, non_blocking=True) for key, value in batch.items() if key != "day"}


def objective(output, batch, config):
    predicted, observed = output["runoff"].float(), batch["runoff"].float()
    loss = config.mse_weight * F.mse_loss(predicted, observed)
    if config.kge_weight:
        loss = loss + config.kge_weight * kge_loss(observed, predicted, batch["station"])
    if "physical_weights" in output and config.entropy_weight:
        alpha = output["physical_weights"].float()
        eps = torch.finfo(alpha.dtype).eps
        # 降低过程门熵。固定消融门的熵为零。
        entropy = -(alpha * alpha.clamp_min(eps).log() + (1 - alpha) * (1 - alpha).clamp_min(eps).log())
        loss = loss + config.entropy_weight * entropy.mean()
    if "candidate_fluxes" in output and config.balance_weight:
        # 可选损失作用于原始候选通量，鼓励模型减少守恒投影所需的改动。
        evap, quickflow, baseflow = output["candidate_fluxes"].float()[:, 1:].unbind(dim=-1)
        available = batch["water_inputs"][:, 1].float() - batch["storage_change"].float() - evap
        process_error = available - quickflow - baseflow
        outlet_error = available - output["candidate_runoff"].float()
        residual = torch.stack((process_error, outlet_error))
        excess = F.relu(residual.abs() - config.balance_tolerance)
        loss = loss + config.balance_weight * excess.square().mean()
    if "gate_delta" in output:
        eligible = batch["has_previous"]
        squared = output["gate_delta"].float().square().mean(dim=-1)
        smoothness = (squared * eligible).sum() / eligible.sum().clamp_min(1)
        loss = loss + config.gate_smoothness_weight * smoothness
    return loss


def make_optimizer(model, config):
    return torch.optim.Adam(
        model.parameters(), lr=config.learning_rate,
        betas=(config.adam_beta1, config.adam_beta2), eps=config.adam_epsilon,
    )


def train_step(model, batch, optimizer, scaler, cfg, device):
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=scaler.is_enabled()):
        output = model(batch)
    if cfg.variant == "lstm":
        observed = batch["runoff"].float()
        if cfg.lstm.target_noise_std:
            observed = observed + torch.randn_like(observed) * cfg.lstm.target_noise_std
        loss = F.mse_loss(output["runoff"].float(), observed)
        if cfg.lstm.loss == "rmse":
            loss = loss.clamp_min(torch.finfo(loss.dtype).tiny).sqrt()
    else:
        loss = objective(output, batch, cfg.training)
    if not torch.isfinite(loss):
        raise FloatingPointError("Non-finite training loss")
    scaler.scale(loss).backward()
    scaler.unscale_(optimizer)
    torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.training.grad_clip)
    scaler.step(optimizer)
    scaler.update()
    return loss.detach()


def train_batches(dataset, batch_size, seed, device, *, samples=None):
    sampler = WeightedRandomSampler(
        dataset.weights, len(dataset) if samples is None else samples,
        replacement=True, generator=torch.Generator().manual_seed(seed),
    )
    return DataLoader(dataset, batch_size=batch_size, sampler=sampler, pin_memory=device.type == "cuda")


def make_scaler(cfg, device):
    return torch.amp.GradScaler("cuda", enabled=device.type == "cuda" and cfg.training.mixed_precision)


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def choose_batch_size(cfg, dataset, device, station_count):
    config = cfg.training
    if len(config.batch_candidates) == 1:
        return config.batch_candidates[0]
    records = []
    for size in config.batch_candidates:
        set_seed(config.seed)
        count = config.benchmark_warmup_steps + config.benchmark_steps
        try:
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            model = create_model(cfg, station_count=station_count).to(device)
            optimizer, scaler = make_optimizer(model, config), make_scaler(cfg, device)
            count_loader = train_batches(dataset, size, config.seed, device, samples=size * count)
            for step, batch in enumerate(count_loader):
                if step == config.benchmark_warmup_steps:
                    synchronize(device)
                    start = time.perf_counter()
                train_step(model, move_batch(batch, device), optimizer, scaler, cfg, device)
            synchronize(device)
            elapsed = time.perf_counter() - start
            records.append({
                "batch_size": size, "status": "OK", "samples_per_second": size * config.benchmark_steps / elapsed,
                "mean_step_seconds": elapsed / config.benchmark_steps, "timed_steps": config.benchmark_steps,
                "samples": size * config.benchmark_steps,
                "peak_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
            })
        except torch.OutOfMemoryError as error:
            records.append({"batch_size": size, "status": "OOM", "error": str(error)})
        finally:
            model = optimizer = scaler = None
            if device.type == "cuda":
                torch.cuda.empty_cache()
    pd.DataFrame(records).to_csv(cfg.output_dir / "batch_benchmark.csv", index=False)
    (cfg.output_dir / "batch_benchmark.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
    valid = [r for r in records if r["status"] == "OK"]
    if not valid:
        raise RuntimeError("All configured batch sizes failed")
    return max(valid, key=lambda r: r["samples_per_second"])["batch_size"]


def collect_predictions(model, dataset, device, batch_size, *, diagnostics=False):
    model.eval()
    chunks = []
    with torch.inference_mode():
        for batch in DataLoader(dataset, batch_size=batch_size, pin_memory=device.type == "cuda"):
            result = model(move_batch(batch, device))
            predicted = result["runoff"].cpu().numpy()
            if not np.isfinite(predicted).all():
                raise FloatingPointError("Non-finite runoff prediction")
            stations, days = batch["station"].numpy(), batch["day"].numpy()
            rows = {
                "station_id": [dataset.data.stations[s] for s in stations],
                "date": [dataset.data.series[s].dates[d] for s, d in zip(stations, days)],
                "observed": batch["runoff"].numpy(), "predicted": predicted,
            }
            if diagnostics:
                for output_key, names, prefix in (
                    ("fluxes", PROCESSES, "flux_"),
                    ("physical_weights", PROCESSES, "weight_pbm_"),
                    ("regime_weights", REGIMES, "weight_regime_"),
                ):
                    if output_key in result:
                        rows.update({
                            prefix + name: column
                            for name, column in zip(names, result[output_key].cpu().numpy().T)
                        })
                if dataset.data.cfg.uses_pbm:
                    rows["pet"], rows["precipitation"] = batch["water_inputs"].numpy().T
                    rows["storage_end"] = batch["storage"].numpy()
                    rows["storage_change"] = batch["storage_change"].numpy()
                if "physical_weights" in result:
                    for name in PROCESSES:
                        rows[f"weight_nn_{name}"] = 1 - rows[f"weight_pbm_{name}"]
            chunks.append(pd.DataFrame(rows))
    return pd.concat(chunks, ignore_index=True)


def atomic_checkpoint(state, path):
    temporary = path.with_suffix(".tmp")
    torch.save(state, temporary)
    temporary.replace(path)


def read_checkpoint(path, data, *, device="cpu"):
    state = torch.load(path, map_location=device, weights_only=True)
    if state["signature"] != protocol_signature(data) or state["stations"] != data.stations:
        raise ValueError("Checkpoint belongs to a different data, station, code or configuration revision")
    return state


def train(data, device):
    cfg = data.cfg
    config = cfg.training
    fit = data.split("train")
    validation = data.split("validation")
    best_path = cfg.output_dir / "best.pt"
    latest_path = cfg.output_dir / "latest.pt"
    state = read_checkpoint(latest_path, data) if latest_path.exists() else None
    signature = protocol_signature(data)
    if cfg.variant == "pbm_only":
        if state is not None:
            raise ValueError("PBM-only expects a separate output directory")
        model = create_model(cfg, station_count=len(data.stations)).to(device)
        rows = collect_predictions(model, validation, device, config.batch_candidates[0])
        metrics = station_metrics(rows)
        metrics.to_csv(cfg.output_dir / "validation_metrics.csv", index=False)
        atomic_checkpoint({
            "model": model.state_dict(), "signature": signature, "stations": data.stations,
            "batch_size": config.batch_candidates[0], "validation_kge": float(metrics["KGE_prime"].median()),
        }, best_path)
        return best_path

    batch_size = state["batch_size"] if state else choose_batch_size(cfg, fit, device, len(data.stations))
    set_seed(config.seed)
    model = create_model(cfg, station_count=len(data.stations)).to(device)
    optimizer, scaler = make_optimizer(model, config), make_scaler(cfg, device)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=config.lr_factor, patience=config.lr_patience,
    )
    start_epoch, stale = 0, 0
    history = []
    frozen = None
    best_score = -float("inf")
    selection_metric = "NSE" if cfg.variant == "lstm" else "KGE_prime"
    if state is not None:
        model.load_state_dict(state["model"], strict=True)
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        start_epoch, stale = state["epoch"], state["stale"]
        history, frozen = state["history"], state["frozen"]
        best_score = frozen["validation_score"]
        atomic_checkpoint(frozen, best_path)
    print(f"INFO variant={cfg.variant} device={device} batch={batch_size} window={config.window} "
          f"stride={config.stride} seed={config.seed} mixed_precision={scaler.is_enabled()}")
    for index in range(start_epoch, config.epochs):
        if cfg.variant == "lstm":
            optimizer.param_groups[0]["lr"] = config.learning_rate * cfg.lstm.rate_factor(index + 1)
        elif stale >= config.early_stop_patience:
            break
        set_seed(config.seed + index)
        model.train()
        loss_sum = torch.zeros((), device=device)
        for batch in train_batches(fit, batch_size, config.seed + index, device):
            count = len(batch["runoff"])
            loss_sum += train_step(model, move_batch(batch, device), optimizer, scaler, cfg, device) * count
        metrics = station_metrics(collect_predictions(model, validation, device, batch_size))
        score = float(metrics[selection_metric].median())
        if not np.isfinite(score):
            raise ValueError(f"Validation {selection_metric} is undefined for every station")
        if cfg.variant != "lstm":
            scheduler.step(score)
        record = {
            "epoch": index + 1, "loss": float(loss_sum / len(fit)),
            f"validation_{selection_metric}": score, "lr": optimizer.param_groups[0]["lr"],
        }
        history.append(record)
        improved = score > best_score
        if improved:
            best_score, stale = score, 0
            frozen = {
                "model": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                "signature": signature, "stations": data.stations, "batch_size": batch_size,
                "validation_score": score, "selection_metric": selection_metric, "epoch": index + 1,
            }
        else:
            stale += 1
        atomic_checkpoint({
            "signature": signature, "stations": data.stations, "epoch": index + 1, "frozen": frozen,
            "stale": stale, "batch_size": batch_size, "model": model.state_dict(),
            "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict(), "history": history,
        }, latest_path)
        if improved:
            atomic_checkpoint(frozen, best_path)
            metrics.to_csv(cfg.output_dir / "validation_metrics.csv", index=False)
        print(f"INFO epoch={index + 1} loss={record['loss']:.6f} validation_{selection_metric}={score:.6f}")
    pd.DataFrame(history).to_csv(cfg.output_dir / "training_history.csv", index=False)
    return best_path
