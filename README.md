# HydroMoE

HydroMoE uses meteorological windows to mix physical and neural experts for snow, evapotranspiration, runoff generation and drainage. A flow-regime mixture and a station calibration layer produce daily discharge.

[中文运行说明](HydroMoE_Architecture_EN.md)

## Run

Install the dependencies with `python -m pip install -r requirements.txt`. Provide an external JSON run file and forcing/observation table. The [configuration reference](HydroMoE_Architecture_EN.md) lists each required field and the physical-provider contract. The repository contains no run-specific configuration values or fitted station parameter files.

PowerShell training and independent evaluation:

```powershell
$env:HYDROMOE_CONFIG = (Resolve-Path ./hydromoe.local.json).Path
$env:HYDROMOE_MODE = 'train'
python MoE_main_enhanced.py

$env:HYDROMOE_MODE = 'test'
python MoE_main_enhanced.py
```

Train each experiment in its own output directory. The training command resumes an interrupted run and selects a checkpoint by validation KGE′ for HydroMoE, or validation NSE for the regional LSTM. The test command exports predictions with basin and date keys, per-basin metrics, and physical/neural and regime gate weights from the same inference pass. A completed test freezes the run directory.

For a regional LSTM search and ensemble, set the run variant to `lstm`, supply the external search specification via `HYDROMOE_LSTM_SEARCH`, and use `python MoE_lstm_baseline.py` for both modes. The search ranks configurations using validation NSE. The frozen ensemble uses the median of the selected members' predictions on matching basin-days.

## Calculation and workflow fixes

- Fixed daily PBM storage carry-over and added a water-balance check. Each station uses externally supplied physical parameters and initial storage.
- Apply the discharge lower bound in physical units to retain low-flow predictions.
- Keep test scores out of training and checkpoint selection. Score the held-out period in a separate run.
- Keep the complete model on the selected CPU or GPU and load checkpoints with strict compatibility checks.

Use a new output directory when retraining with this revision. Architecture settings, optimizer settings, and fitted station parameters are supplied through the external configuration interfaces.
