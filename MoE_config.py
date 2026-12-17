"""读取外部运行配置。公布字段和校验规则，运行值由使用者提供。"""
from dataclasses import dataclass
import json
import math
from pathlib import Path

DRIVERS = ("pet", "precip", "temp")
PROCESSES = ("snow", "et", "runoff", "drainage")
REGIMES = ("low", "medium", "high")


@dataclass(frozen=True)
class ModelConfig:
    context_width: int
    attention_heads: int
    attention_layers: int
    process_width: int
    gate_width: int
    gate_inner_width: int
    regime_width: int
    calibration_width: int
    station_embedding_width: int
    dropout: float
    gate_inner_dropout: float
    gate_initial_bias: float

    def __post_init__(self):
        dimensions = (
            self.context_width, self.attention_heads, self.attention_layers,
            self.process_width, self.gate_width, self.gate_inner_width,
            self.regime_width, self.calibration_width, self.station_embedding_width,
        )
        if any(type(value) is not int or value < 1 for value in dimensions):
            raise ValueError("Model widths, head count and layer count must be positive integers")
        if self.context_width % self.attention_heads:
            raise ValueError("context_width must be divisible by attention_heads")
        if not all(0 <= p < 1 for p in (self.dropout, self.gate_inner_dropout)):
            raise ValueError("Dropout probabilities must be in [0, 1)")
        if not math.isfinite(self.gate_initial_bias):
            raise ValueError("gate_initial_bias must be finite")


@dataclass(frozen=True)
class LSTMConfig:
    hidden_size: int
    layers: int
    output_dropout: float
    forget_bias: float
    target_noise_std: float
    loss: str
    learning_rate_schedule: list[list[float]]

    def __post_init__(self):
        if any(type(n) is not int or n < 1 for n in (self.hidden_size, self.layers)):
            raise ValueError("LSTM dimensions must be positive integers")
        if not 0 <= self.output_dropout < 1 or not math.isfinite(self.forget_bias):
            raise ValueError("Invalid LSTM dropout or forget bias")
        if not math.isfinite(self.target_noise_std) or self.target_noise_std < 0:
            raise ValueError("Invalid LSTM target noise")
        if self.loss not in {"mse", "rmse"}:
            raise ValueError("LSTM loss must be mse or rmse")
        previous_epoch = 0
        for epoch, factor in self.learning_rate_schedule:
            if type(epoch) is not int or epoch <= previous_epoch or not 0 < factor <= 1:
                raise ValueError("LSTM schedule expects increasing epoch numbers and factors in (0, 1]")
            previous_epoch = epoch

    def rate_factor(self, epoch):
        return math.prod(factor for start, factor in self.learning_rate_schedule if epoch >= start)

@dataclass(frozen=True)
class TrainingConfig:
    window: int
    stride: int
    batch_candidates: list[int]
    benchmark_warmup_steps: int
    benchmark_steps: int
    epochs: int
    early_stop_patience: int
    learning_rate: float
    adam_beta1: float
    adam_beta2: float
    adam_epsilon: float
    lr_factor: float
    lr_patience: int
    grad_clip: float
    mse_weight: float
    kge_weight: float
    entropy_weight: float
    balance_weight: float
    balance_tolerance: float
    seed: int
    mixed_precision: bool
    gate_smoothness_weight: float | None = None

    def __post_init__(self):
        counts = (self.window, self.stride, self.benchmark_steps, self.epochs, self.early_stop_patience)
        if any(type(value) is not int or value < 1 for value in counts):
            raise ValueError("Window, stride, benchmark steps, epochs and early-stop patience must be positive integers")
        nonnegative_int = (self.seed, self.lr_patience, self.benchmark_warmup_steps)
        if any(type(value) is not int or value < 0 for value in nonnegative_int):
            raise ValueError("Seed, scheduler patience and benchmark warmup must be nonnegative integers")
        if not self.batch_candidates or any(type(b) is not int or b < 1 for b in self.batch_candidates):
            raise ValueError("batch_candidates must be a nonempty list of positive integers")
        if len(set(self.batch_candidates)) != len(self.batch_candidates):
            raise ValueError("batch_candidates must be unique")
        if len(self.batch_candidates) > 1 and self.benchmark_warmup_steps < 1:
            raise ValueError("Benchmarking multiple batch sizes requires warmup")
        positive = (self.learning_rate, self.adam_epsilon, self.grad_clip, self.mse_weight)
        nonnegative = (self.kge_weight, self.entropy_weight, self.balance_weight, self.balance_tolerance)
        if any(not math.isfinite(v) or v <= 0 for v in positive):
            raise ValueError("Learning rate, Adam epsilon, clipping and MSE weight must be finite and positive")
        if any(not math.isfinite(v) or v < 0 for v in nonnegative):
            raise ValueError("KGE, regularizer weights and balance tolerance must be finite and nonnegative")
        if not (0 < self.lr_factor < 1 and 0 <= self.adam_beta1 < 1 and 0 <= self.adam_beta2 < 1):
            raise ValueError("Invalid Adam beta or learning-rate reduction factor")
        if self.gate_smoothness_weight is not None and (
            not math.isfinite(self.gate_smoothness_weight) or self.gate_smoothness_weight < 0
        ):
            raise ValueError("Gate smoothness weight must be finite and nonnegative")
        if type(self.mixed_precision) is not bool:
            raise ValueError("mixed_precision must be a JSON boolean")


@dataclass(frozen=True)
class RunConfig:
    data_path: Path
    output_dir: Path
    train_start: str
    train_end: str
    validation_end: str
    test_end: str
    variant: str
    training: TrainingConfig
    model: ModelConfig | None = None
    pbm_parameters: Path | None = None
    pbm_provider: str | None = None
    lstm: LSTMConfig | None = None

    def __post_init__(self):
        valid_variants = {"hydromoe", "pbm_only", "nn_only", "lstm", *(f"pbm_{p}" for p in PROCESSES)}
        if self.variant == "lstm" and self.lstm is None:
            raise ValueError("The lstm variant requires its external lstm configuration")
        if self.variant not in {"lstm", "pbm_only"} and self.model is None:
            raise ValueError("This variant requires the external neural model configuration")
        if self.variant not in valid_variants:
            raise ValueError(f"Unknown variant: {self.variant}")
        if self.uses_pbm and self.pbm_parameters is None:
            raise ValueError("This variant requires an external pbm_parameters file")
        for path in (self.data_path, self.pbm_parameters):
            if path is not None and not path.is_file():
                raise FileNotFoundError(path)
        if self.pbm_provider is not None and (
            not isinstance(self.pbm_provider, str) or self.pbm_provider.count(":") != 1
        ):
            raise ValueError("pbm_provider must be module:function")

    @property
    def uses_pbm(self):
        return self.variant not in {"lstm", "nn_only"}

    @classmethod
    def load(cls, path):
        path = Path(path).resolve()
        values = json.loads(path.read_text(encoding="utf-8"))
        for key in ("data_path", "output_dir", "pbm_parameters"):
            if values.get(key) is not None:
                values[key] = (path.parent / values[key]).resolve()
        if values.get("model") is not None:
            values["model"] = ModelConfig(**values["model"])
        values["training"] = TrainingConfig(**values["training"])
        if values.get("lstm") is not None:
            values["lstm"] = LSTMConfig(**values["lstm"])
        return cls(**values)
