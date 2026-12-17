"""HydroMoE 训练与留出期评估入口。"""
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path

import torch

from MoE_config import RunConfig
from MoE_data_loader import DailyData, write_time_audit
from MoE_hybrid_model import create_model
from MoE_metrics import check_water_balance, station_metrics
from MoE_trainer_enhanced import collect_predictions, read_checkpoint, train


@contextmanager
def run_lock(output):
    """阻止同一运行目录被多个训练或测试进程同时写入。"""
    lock = output / ".run.lock"
    with lock.open("x", encoding="utf-8") as stream:
        stream.write(str(os.getpid()))
    try:
        yield
    finally:
        lock.unlink()

def run(config, *, mode="train"):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    output = config.output_dir
    if mode not in {"train", "test"}:
        raise ValueError("HYDROMOE_MODE must be train or test")
    output.mkdir(parents=True, exist_ok=True)
    with run_lock(output):
        return run_locked(config, output, mode, device)


def run_locked(config, output, mode, device):
    checkpoint = output / "best.pt"
    completion = output / "test_complete.json"
    if mode == "train":
        if completion.exists():
            raise ValueError("This experiment has a frozen test result. Use a separate output directory for training.")
        data = DailyData(config)
        write_time_audit(data, output / "水文状态信息.txt")
        return train(data, device)

    if not checkpoint.is_file():
        raise FileNotFoundError(f"No frozen validation-selected checkpoint: {checkpoint}")
    if completion.exists():
        raise FileExistsError(f"Test was already completed: {completion}")
    # 独立测试专用入口。测试产物不会进入训练采样、率定或选模。
    data = DailyData(config, include_test=True)
    state = read_checkpoint(checkpoint, data)
    latest = output / "latest.pt"
    if latest.exists():
        expected = read_checkpoint(latest, data)["frozen"]
        if expected["epoch"] != state["epoch"]:
            raise ValueError("The best checkpoint is stale. Resume training to recover it before test.")
    model = create_model(config, station_count=len(data.stations)).to(device)
    model.load_state_dict(state["model"], strict=True)
    predictions = collect_predictions(model, data.split("test"), device, state["batch_size"], diagnostics=True)
    balance = None
    if config.uses_pbm:
        predictions["water_balance_residual"], balance = check_water_balance(
            predictions, enforce_pet_limit=config.variant != "pbm_only"
        )
        balance.to_csv(output / "test_water_balance.csv", index=False)
    metrics = station_metrics(predictions)
    predictions.to_csv(output / "test_predictions.csv", index=False)
    metrics.to_csv(output / "test_metrics.csv", index=False)
    write_time_audit(data, output / "水文状态信息.txt")
    manifest = {
        "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        "station_count": len(data.stations),
        "median_metrics": {
            key: float(value) if value == value else None
            for key, value in metrics.drop(columns="station_id").median().items()
        },
    }
    if balance is not None:
        manifest["water_balance_mm"] = {
            "max_abs_daily_residual": float(balance["max_abs_daily_residual_mm"].max()),
            "max_abs_cumulative_residual": float(balance["cumulative_residual_mm"].abs().max()),
        }
    temporary = completion.with_suffix(".tmp")
    temporary.write_text(json.dumps(manifest, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(completion)
    print(f"INFO frozen test results: {completion}")
    return completion


def main():
    default_path = Path(__file__).resolve().with_name("hydromoe.local.json")
    path = Path(os.environ.get("HYDROMOE_CONFIG", default_path))
    if not path.is_file():
        raise FileNotFoundError("Provide an external run configuration with HYDROMOE_CONFIG. See README.md.")
    run(RunConfig.load(path), mode=os.environ.get("HYDROMOE_MODE", "train"))


if __name__ == "__main__":
    main()
