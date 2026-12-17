# HydroMoE

HydroMoE uses meteorological windows to mix physical and neural experts for snow, evapotranspiration, runoff generation and drainage. A flow-regime mixture and a station calibration layer produce daily discharge. The public implementation follows the experimental interface in the [paper](https://doi.org/10.1038/s43247-026-03799-z) and [Supplementary Information](https://static-content.springer.com/esm/art%3A10.1038%2Fs43247-026-03799-z/MediaObjects/43247_2026_3799_MOESM2_ESM.pdf), particularly Tables S8–S12.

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

## Reproducibility

This revision uses PET, precipitation and temperature as model inputs. Discharge observations serve as supervision and evaluation targets. The physical model runs continuously with externally supplied training-period parameters. Configuration choices that resolve ambiguities in the supplement are documented in the configuration reference.

The historical checkpoints and published scores are not reproduced by this revision. The corrected implementation requires fresh training and independent evaluation.
