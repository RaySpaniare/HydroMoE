# HydroMoE 运行与模型接口

[论文正文](https://doi.org/10.1038/s43247-026-03799-z) · [补充材料 S8–S12 与 S2–S5](https://static-content.springer.com/esm/art%3A10.1038%2Fs43247-026-03799-z/MediaObjects/43247_2026_3799_MOESM2_ESM.pdf)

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

随代码提供的 S2 参考实现读取以下参数名，无默认物理参数或初始状态值。

| 过程 | 字段 |
| --- | --- |
| 雨雪分配 | `snow_transition_temperature`、`snow_transition_slope` |
| 融雪 | `melt_temperature`、`melt_factor`、`melt_transition_slope` |
| 蒸散 | `et_stress`、`et_scale` |
| 地表径流和补给 | `soil_capacity`、`runoff_shape`、`percolation_rate` |
| 地下水退水 | `linear_recession`、`nonlinear_recession` |
| 初始状态 | `initial_snow`、`initial_soil`、`initial_groundwater` |

使用自己的 HydroPy 或 CMA-ES 参数结构时，通过 `pbm_provider` 接入受信任的 Python 函数。该函数仅接收 `station_id`、日序 `dates`、按 PET、降水、气温排列的原量纲 `forcings` 和该站点的 `parameters`。返回 `(fluxes, storage, storage_change)`。其中 `fluxes` 列顺序为融雪、实际蒸散、地表出流、地下出流。后两项用于径流，融雪是系统内部通量。后两个数组分别为每日日末总储量与日变化。物理批次按完整站点记录回放，代码逐日检查储量连续性和水量闭合。物理模拟失败会报告站点和错误。

## 补充材料中的实现口径

- S9 的时序编码采用注意力、残差和 LayerNorm。过程专家以时序上下文为输入，Sigmoid 给出物理权重，神经权重为其补数。三水期专家按 Softmax 汇总，站点校准以站点嵌入、当天三项气象和过程物理门权重的均值、标准差为输入。
- S8 将物理参数列为离线率定后固定，S2 部分文字同时描述端到端可微物理参数。此实现采用 S8 的参数冻结方式，训练梯度更新神经专家、过程门、水期专家和站点校准。参考内核采用随温度升高而降低的降雪比例、受雪储量约束的融雪、受供需约束的蒸散和保守的地下水更新。使用外部内核可复用原始物理实现和参数字段。
- 使用 S10 的 Adam、验证期 KGE′ 调度与选模、物理量纲的组合损失。门熵和相邻日期平滑都有独立接口。水量平衡软惩罚分别检查混合过程出流与最终出口径流，使用固定 PBM 储量变化作为参考。严格逐日闭合适用于物理内核，最终混合预测受软约束。
- 按 S5 逐站计算 NSE 和使用变异系数比的 KGE′。无有效样本、零方差等导致指标未定义时保留缺失值。门控逐日序列和预测从同一验证选定检查点导出。
- 公开配置需由使用者从论文或自己的研究协议填入。历史检查点来自旧运行链，新模型无法与其权重结构兼容。当前实现需要重新训练和独立评分。

## 区域 LSTM 与集成

`lstm` 对象要求 `hidden_size`、`layers`、`output_dropout`、`forget_bias`、`target_noise_std`、`loss` 和 `learning_rate_schedule`。损失可选 `mse` 或 `rmse`。学习率计划为按生效轮次递增的 `[epoch, factor]` 数组，因子作用于当前学习率。

`MoE_lstm_baseline.py` 的 `HYDROMOE_LSTM_SEARCH` 指向另一份外部 JSON，含 `search_space`、`trial_count`、`top_count`、`search_seed` 和 `ensemble_seeds`。`search_space` 给出 `lstm` 各字段及 `batch_size` 的候选数组。搜索阶段只按验证 NSE 选择配置。固定入选配置后按外部种子列表训练成员，冻结检查点，再通过测试模式按站点和日期对成员输出取中位数。这样 LSTM 和 HydroMoE 使用相同气象输入及评价数据口径。
