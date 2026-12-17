"""按补充表 S11–S12 执行外部配置的 LSTM 搜索和集成。"""
from dataclasses import asdict, fields, replace
from itertools import product
import hashlib
import json
import os
from pathlib import Path
import random

import numpy as np
import torch

from MoE_config import LSTMConfig, RunConfig
from MoE_data_loader import DailyData
from MoE_hybrid_model import create_model
from MoE_main_enhanced import run_lock
from MoE_metrics import station_metrics
from MoE_trainer_enhanced import collect_predictions, read_checkpoint, train


def search_configurations(spec):
    keys = [field.name for field in fields(LSTMConfig)] + ["batch_size"]
    space = spec["search_space"]
    if set(space) != set(keys) or any(not isinstance(v, list) or not v for v in space.values()):
        raise ValueError("search_space must contain a nonempty candidate list for each LSTM field and batch_size")
    count = spec["trial_count"]
    keep = spec["top_count"]
    seeds = spec["ensemble_seeds"]
    combinations = list(product(*(space[key] for key in keys)))
    if type(count) is not int or type(keep) is not int or not 0 < keep <= count <= len(combinations):
        raise ValueError("Require top_count <= trial_count <= number of search combinations")
    if not seeds or len(set(seeds)) != len(seeds) or any(type(s) is not int or s < 0 for s in seeds):
        raise ValueError("ensemble_seeds must contain distinct nonnegative integers")
    rng = random.Random(spec["search_seed"])
    for values in rng.sample(combinations, count):
        suggested = dict(zip(keys, values))
        size = suggested.pop("batch_size")
        yield LSTMConfig(**suggested), size


def member_config(config, subdir, model, batch_size, seed):
    training = replace(config.training, batch_candidates=[batch_size], seed=seed)
    return replace(config, output_dir=config.output_dir / subdir, training=training, lstm=model)


def fit_member(config, data, device):
    config.output_dir.mkdir(parents=True, exist_ok=True)
    data.cfg = config
    with run_lock(config.output_dir):
        path = train(data, device)
    return path, read_checkpoint(path, data)["validation_score"]


def train_ensemble(config, spec, device):
    root = config.output_dir
    # 配置只影响模型和训练，所有成员共享冻结的数据及划分。
    data = DailyData(config)
    trials = []
    for index, (model, size) in enumerate(search_configurations(spec)):
        candidate = member_config(config, f"search/{index}", model, size, spec["search_seed"])
        _, score = fit_member(candidate, data, device)
        trials.append((score, index, model, size))
    ranked = sorted(trials, key=lambda row: (-row[0], row[1]))
    rows = []
    for score, index, model, size in ranked[:spec["top_count"]]:
        for seed in spec["ensemble_seeds"]:
            directory = f"members/{index}/{seed}"
            candidate = member_config(config, directory, model, size, seed)
            checkpoint, _ = fit_member(candidate, data, device)
            rows.append({
                "directory": directory, "lstm": asdict(model), "batch_size": size, "seed": seed,
                "search_validation_NSE": score, "sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
            })
    temporary = root / "ensemble.tmp"
    temporary.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    temporary.replace(root / "ensemble.json")


def test_ensemble(config, device):
    root = config.output_dir
    members = json.loads((root / "ensemble.json").read_text(encoding="utf-8"))
    if not members:
        raise ValueError("Empty ensemble manifest")
    data = DailyData(config, include_test=True)
    windows = data.split("test")
    ensemble = np.empty((len(members), len(windows)), dtype=np.float32)
    for index, member in enumerate(members):
        candidate = member_config(config, member["directory"], LSTMConfig(**member["lstm"]),
                                  member["batch_size"], member["seed"])
        data.cfg = candidate
        path = candidate.output_dir / "best.pt"
        if hashlib.sha256(path.read_bytes()).hexdigest() != member["sha256"]:
            raise ValueError(f"Frozen ensemble member was changed: {path}")
        state = read_checkpoint(path, data)
        model = create_model(candidate, station_count=len(data.stations)).to(device)
        model.load_state_dict(state["model"], strict=True)
        predictions = collect_predictions(model, windows, device, state["batch_size"])
        ensemble[index] = predictions["predicted"].to_numpy()
    predictions["predicted"] = np.median(ensemble, axis=0, overwrite_input=True)
    station_metrics(predictions).to_csv(root / "test_metrics.csv", index=False)
    predictions.to_csv(root / "test_predictions.csv", index=False)
    temporary = root / "test_complete.tmp"
    manifest_hash = hashlib.sha256((root / "ensemble.json").read_bytes()).hexdigest()
    temporary.write_text(json.dumps({"ensemble_sha256": manifest_hash}), encoding="utf-8")
    temporary.replace(root / "test_complete.json")


def main():
    root = Path(__file__).resolve().parent
    run_path = Path(os.environ.get("HYDROMOE_CONFIG", root / "hydromoe.local.json"))
    config = RunConfig.load(run_path)
    if config.variant != "lstm":
        raise ValueError("The ensemble entry requires variant=lstm in HYDROMOE_CONFIG")
    mode = os.environ.get("HYDROMOE_MODE", "train")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    config.output_dir.mkdir(parents=True, exist_ok=True)
    with run_lock(config.output_dir):
        if (config.output_dir / "test_complete.json").exists():
            raise ValueError("A frozen ensemble test already exists in this output directory")
        if mode == "train":
            search_path = Path(os.environ.get("HYDROMOE_LSTM_SEARCH", root / "lstm-search.local.json"))
            train_ensemble(config, json.loads(search_path.read_text(encoding="utf-8")), device)
        elif mode == "test":
            test_ensemble(config, device)
        else:
            raise ValueError("HYDROMOE_MODE must be train or test")


if __name__ == "__main__":
    main()
