# HydroMoE

HydroMoE combines physical and neural experts for snow, evapotranspiration, runoff generation, and drainage. A flow-regime mixture and station calibration layer produce daily streamflow from PET, precipitation, and air temperature.

## Setup and run

Install the dependencies:

```powershell
python -m pip install -r requirements.txt
```

Supply an external JSON configuration and a daily forcing and observation table. Run training and held-out evaluation separately:

```powershell
$env:HYDROMOE_CONFIG = (Resolve-Path ./hydromoe.local.json).Path
$env:HYDROMOE_MODE = 'train'
python MoE_main_enhanced.py

$env:HYDROMOE_MODE = 'test'
python MoE_main_enhanced.py
```

Training resumes an interrupted run and selects the HydroMoE checkpoint by validation KGE′ or the regional LSTM checkpoint by validation NSE. Testing writes dated streamflow predictions, per-basin metrics, and the applicable gate weights from the selected checkpoint. A completed test freezes the output directory. Use a separate directory for each experiment.

The CSV or Parquet input must contain `station_id`, `date`, `pet`, `precip`, `temp`, and `runoff`. The built-in PBM also requires `day_length_fraction` in the forcing table. It uses this field only for physical snowmelt. Use string station IDs to preserve leading zeros. PET, precipitation, and runoff use mm/day. Temperature uses °C. Each basin needs consecutive daily forcing records. Duplicate dates and missing forcing values raise errors. Missing or negative observed runoff is excluded from supervision and scoring. Validation and test input windows can use antecedent weather from the preceding period.

## External configuration

Relative paths are resolved from the JSON file.

| Field | Purpose |
| --- | --- |
| `data_path`, `output_dir` | Input table and experiment output directory |
| `train_start`, `train_end`, `validation_end`, `test_end` | ISO dates. Validation and test start on the day after the preceding period ends |
| `variant` | `hydromoe`, `pbm_only`, `nn_only`, `pbm_snow`, `pbm_et`, `pbm_runoff`, `pbm_drainage`, or `lstm`. A single-process ablation fixes the corresponding gate to the physical expert |
| `model` | Neural model settings for HydroMoE and its ablations |
| `training` | Window, optimization, and batch settings |
| `pbm_parameters` | External station parameter file required by variants that use the PBM |
| `pbm_provider` | Optional trusted Python callable specified as `module:function` |
| `lstm` | Required settings for the regional LSTM variant |

### Model fields

| Field | Purpose |
| --- | --- |
| `context_width`, `attention_heads`, `attention_layers` | Attention width, head count, and depth. The width must be divisible by the head count |
| `process_width` | Hidden width of each process expert |
| `gate_width`, `gate_inner_width` | The two gate MLP widths |
| `regime_width` | Hidden width of each flow-regime expert |
| `calibration_width`, `station_embedding_width` | Calibration MLP and station embedding widths |
| `dropout`, `gate_inner_dropout` | General dropout and second gate-layer dropout |
| `gate_initial_bias` | Initial logit bias toward the physical expert |

### Training fields

| Field | Purpose |
| --- | --- |
| `window`, `stride` | Forcing window length and training stride. Evaluation produces daily predictions |
| `batch_candidates` | Positive batch sizes. A single candidate fixes the batch size. Multiple candidates trigger a training benchmark |
| `benchmark_warmup_steps`, `benchmark_steps` | Warmup and timed updates per candidate |
| `epochs`, `early_stop_patience` | Training budget and HydroMoE early-stopping patience |
| `learning_rate`, `adam_beta1`, `adam_beta2`, `adam_epsilon` | Adam settings |
| `lr_factor`, `lr_patience` | HydroMoE learning-rate reduction factor and plateau patience |
| `grad_clip` | Gradient norm limit |
| `mse_weight`, `kge_weight`, `entropy_weight` | Runoff MSE, KGE′ loss, and process gate entropy weights |
| `balance_weight`, `balance_tolerance` | Optional weight and tolerance for the unconstrained candidate-flux penalty |
| `gate_smoothness_weight` | Optional penalty on changes in consecutive process gate weights |
| `seed`, `mixed_precision` | Random seed and CUDA mixed-precision flag |

## PBM and water balance

The built-in physical branch uses the same six-store time-step equations as [Hydromoe-PBM](https://github.com/RaySpaniare/Hydromoe-PBM/blob/9277963/pbm_core.py). Total storage includes snow, canopy, soil, surface water, upper groundwater, and lower groundwater. The four process-expert interfaces expose snowmelt, actual ET, surface runoff, and combined interflow and baseflow.

The parameter JSON contains `calibration_start`, `calibration_end`, and `station_parameters`. Both calibration dates must lie within the training period. The station parameter object uses the exact station IDs in the input. No fitted values, initial storage values, or canopy fractions are bundled.

| Process | Fields |
| --- | --- |
| Snow | `t_snow_thresh`, `t_snow_range`, `k_melt_day`, `k_melt_base` |
| Canopy and ET | `s_can_max`, `s_wilt_frac`, `gamma_t`, `delta_et`, `canopy_fraction` |
| Soil and surface | `s_max`, `beta_t`, `k_drain`, `lag_srf` |
| Groundwater | `lag_int`, `k_perc`, `lag_gw` |
| Initial state | `initial_storage` in snow, canopy, soil, surface, upper groundwater, lower groundwater order |

For input prepared by Hydromoe-PBM, rename `Station_ID`, `Date`, `PET`, `P`, `T`, `Runoff`, and `Day_Length_Frac` to the corresponding fields listed above. Supply each basin's canopy fraction and starting stores in the external parameter file.

To use a different kernel and parameter layout, supply a `pbm_provider` that accepts keyword arguments `station_id`, `dates`, `forcings`, and `parameters`. The forcing columns are PET, precipitation, and temperature. Return `(fluxes, storage, storage_change)`. The flux columns are snowmelt, actual ET, surface outflow, and groundwater outflow. The two storage arrays represent end-of-day total storage and its daily change.

The PBM carries storage across the daily record. HydroMoE uses the resulting total storage change to determine the water available each day. It jointly constrains the final discharge and actual evapotranspiration so their sum equals precipitation minus storage change, both fluxes are nonnegative, and actual ET stays below PET. It allocates the final discharge to surface and groundwater outflow using the mixed process estimates. A single-process ablation preserves its fixed physical outlet flux. A fixed physical ET candidate remains subject to the final PET and available-water bounds. The stand-alone PBM uses the reference ET equation unchanged. Its audit reports days where actual ET exceeds PET without altering that equation. Snowmelt remains an internal transfer.

The neural corrections redistribute daily outflows against the continuous PBM storage trajectory. They do not advance a separate hybrid storage state. Pure neural and LSTM controls lack physical storage and are evaluated without this constraint.

Evaluation checks the daily balance and independently compares cumulative precipitation, actual ET, and final discharge against the storage difference across the evaluation period. The per-day residual and end-of-day storage are exported in `test_predictions.csv`. Basin summaries are written to `test_water_balance.csv` and the largest absolute daily and cumulative residuals to `test_complete.json`. This revision requires a new training run and six-store parameter inputs.

## Regional LSTM ensemble

The `lstm` object supplies `hidden_size`, `layers`, `output_dropout`, `forget_bias`, `target_noise_std`, `loss`, and `learning_rate_schedule`. Choose `mse` or `rmse` for the loss. The schedule is an array of increasing `[epoch, factor]` pairs.

For the ensemble, use `python MoE_lstm_baseline.py` with the same training and test modes. Set `HYDROMOE_LSTM_SEARCH` to an external JSON with `search_space`, `trial_count`, `top_count`, `search_seed`, and `ensemble_seeds`. The search space contains candidate arrays for each `lstm` field and `batch_size`. Configurations are ranked on validation NSE. Held-out inference takes the median prediction across frozen members on each basin-day.

## Citation

[HydroMoE article](https://doi.org/10.1038/s43247-026-03799-z)
