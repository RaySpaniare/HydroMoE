# HydroMoE 运行与模型接口

## 数据与运行文件

`HYDROMOE_CONFIG` 指向仓库外或本地忽略的 JSON。路径相对于 JSON 文件所在目录解析。支持 CPU 及 GPU，FP16 仅在 GPU 上启用。训练和测试分别运行，具体命令见 [README](README.md)。

数据文件支持 CSV 和 Parquet。提供 `station_id`、`date`、`pet`、`precip`、`temp`、`runoff`。站号采用字符串以保留前导零，气象单位是 mm/day、mm/day 和 °C，径流单位是 mm/day。气象序列按站点连续逐日排列，验证和测试所需的前置气象窗口允许跨期。无效或缺失径流保留为缺测，训练和指标计算使用有效观测。气象缺值、日期断档和重复会直接报错。

| 配置字段 | 类型与用途 |
| --- | --- |
| `data_path`、`output_dir` | 输入表和本地实验输出目录 |
| `train_start`、`train_end`、`validation_end`、`test_end` | ISO 日期。验证和测试从上一期间终点翌日开始 |
| `variant` | `hydromoe`、`pbm_only`、`nn_only`、`pbm_snow`、`pbm_et`、`pbm_runoff`、`pbm_drainage` 或 `lstm`。单过程消融将相应门固定到物理支路，其余支路继续训练 |
| `model` | HydroMoE 及其神经消融需要的模型对象 |
| `training` | 训练与窗口配置对象 |
| `pbm_parameters` | 使用物理支路时需提供的训练期率定参数 JSON |
| `pbm_provider` | 可选。按 `module:function` 指向使用者提供的物理内核 |
| `lstm` | 区域 LSTM 的外部配置对象 |

### 模型对象

| 字段 | 类型与用途 |
| --- | --- |
| `context_width`、`attention_heads`、`attention_layers` | 正整数。注意力上下文宽度、头数和层数 |
| `process_width` | 正整数。过程 MLP 隐层宽度 |
| `gate_width`、`gate_inner_width` | 正整数。门控 MLP 两个隐层宽度 |
| `regime_width` | 正整数。水期专家隐层宽度 |
| `calibration_width`、`station_embedding_width` | 正整数。站点校准隐层及嵌入宽度 |
| `dropout`、`gate_inner_dropout` | 概率。通用 dropout 和门控第二隐层 dropout |
| `gate_initial_bias` | 实数。过程物理权重的初始 logit 偏置 |

### 训练对象

| 字段 | 类型与用途 |
| --- | --- |
| `window`、`stride` | 正整数。输入窗口和训练采样步长。验证、测试逐日输出 |
| `batch_candidates` | 正整数数组。仅传一个候选时固定批量，多候选时用真实训练步骤测速 |
| `benchmark_warmup_steps`、`benchmark_steps` | 整数。每个候选的预热与计时步数 |
| `epochs`、`early_stop_patience` | 正整数。训练轮数和 HydroMoE 提前停止耐心 |
| `learning_rate`、`adam_beta1`、`adam_beta2`、`adam_epsilon` | Adam 优化设置 |
| `lr_factor`、`lr_patience` | HydroMoE 验证停滞时的学习率缩减因子和等待轮数 |
| `grad_clip` | 梯度范数上限 |
| `mse_weight`、`kge_weight`、`entropy_weight` | 原量纲 MSE、流域 KGE′ 损失和门熵系数 |
| `balance_weight`、`balance_tolerance` | 水量平衡软惩罚的系数和容差 |
| `gate_smoothness_weight` | 可选。启用时惩罚相邻目标日过程门权重变化 |
| `seed`、`mixed_precision` | 整数随机种子和布尔 FP16 开关 |

### 训练期 PBM 参数

外部 JSON 的 `calibration_start` 和 `calibration_end` 声明率定期，两者须落在训练期间。`station_parameters` 以输入数据中的完整站号为键，每站对应一组私有参数。使用者负责确保文件中的率定期声明与实际率定流程一致。

内置物理内核读取以下字段。物理参数和初始状态由外部文件传入。

| 过程 | 字段 |
| --- | --- |
| 雨雪分配 | `snow_transition_temperature`、`snow_transition_slope` |
| 融雪 | `melt_temperature`、`melt_factor`、`melt_transition_slope` |
| 蒸散 | `et_stress`、`et_scale` |
| 地表径流和补给 | `soil_capacity`、`runoff_shape`、`percolation_rate` |
| 地下水退水 | `linear_recession`、`nonlinear_recession` |
| 初始状态 | `initial_snow`、`initial_soil`、`initial_groundwater` |

使用自己的 HydroPy 或 CMA-ES 参数结构时，通过 `pbm_provider` 接入受信任的 Python 函数。该函数仅接收 `station_id`、日序 `dates`、按 PET、降水、气温排列的原量纲 `forcings` 和该站点的 `parameters`。返回 `(fluxes, storage, storage_change)`。其中 `fluxes` 列顺序为融雪、实际蒸散、地表出流、地下出流。后两项用于径流，融雪是系统内部通量。后两个数组分别为每日日末总储量与日变化。物理批次按完整站点记录回放，代码逐日检查储量连续性和水量闭合。物理模拟失败会报告站点和错误。

## 计算与运行修复

- PBM 使用逐站参数并连续更新雪、土壤和地下水储量。按日校验水量闭合和储量连续性。
- 低流量约束在物理量纲下应用。过程门输出物理与神经两路权重，水期权重通过 Softmax 汇总。
- 逐站计算 NSE 和 KGE′。有效样本不足或指标未定义时保留缺失值。
- 训练和选模只读取训练期和验证期，独立测试由单独的命令运行。逐日门控和径流预测使用同一个检查点。
- CPU 和 GPU 路径使用统一的模型设备和严格的检查点校验。重训时使用新的实验输出目录。

## 区域 LSTM 与集成

`lstm` 对象要求 `hidden_size`、`layers`、`output_dropout`、`forget_bias`、`target_noise_std`、`loss` 和 `learning_rate_schedule`。损失可选 `mse` 或 `rmse`。学习率计划为按生效轮次递增的 `[epoch, factor]` 数组，因子作用于当前学习率。

`MoE_lstm_baseline.py` 的 `HYDROMOE_LSTM_SEARCH` 指向另一份外部 JSON，含 `search_space`、`trial_count`、`top_count`、`search_seed` 和 `ensemble_seeds`。`search_space` 给出 `lstm` 各字段及 `batch_size` 的候选数组。搜索阶段只按验证 NSE 选择配置。固定入选配置后按外部种子列表训练成员，冻结检查点，再通过测试模式按站点和日期对成员输出取中位数。这样 LSTM 和 HydroMoE 使用相同气象输入及评价数据口径。
