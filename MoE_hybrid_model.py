"""按补充表 S9 构建过程门控、水期汇总和站点校准。"""
import math

import torch
from torch import nn
from torch.nn import functional as F

from MoE_config import DRIVERS, PROCESSES, REGIMES


class ModuleGate(nn.Sequential):
    def __init__(self, config, outputs):
        super().__init__(
            nn.Linear(config.context_width, config.gate_width),
            nn.LayerNorm(config.gate_width),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.gate_width, config.gate_inner_width),
            nn.GELU(),
            nn.Dropout(config.gate_inner_dropout),
            nn.Linear(config.gate_inner_width, outputs),
        )


def close_outlet_budget(runoff, fluxes, batch, variant):
    """用连续 PBM 的总储量变化约束最终出口与蒸散，保留指定消融通量。"""
    pet, precip = batch["water_inputs"].double().unbind(dim=-1)
    water = (precip - batch["storage_change"].double()).clamp_min(0)
    _, candidate_et, quick, base = fluxes.double().unbind(dim=-1)
    lower = (water - pet).clamp_min(0)

    # 在 Q + ET = P - ΔS、0 ≤ ET ≤ PET 下最小化两项通量的平方改动。
    proposed = (water + runoff.double() - candidate_et) / 2
    if variant == "pbm_et":
        fixed_et = torch.minimum(batch["pbm_fluxes"][:, 1], pet)
        proposed = water - fixed_et
        lower = torch.zeros_like(water)
    elif variant in {"pbm_runoff", "pbm_drainage"}:
        fixed_index = 2 if variant == "pbm_runoff" else 3
        fixed_outflow = batch["pbm_fluxes"][:, fixed_index]
        lower = torch.maximum(lower, fixed_outflow)

    outlet = torch.minimum(water, torch.maximum(proposed, lower))
    aet = water - outlet
    if variant == "pbm_runoff":
        quick = torch.minimum(outlet, fixed_outflow)
        base = outlet - quick
    elif variant == "pbm_drainage":
        base = torch.minimum(outlet, fixed_outflow)
        quick = outlet - base
    else:
        combined = quick + base
        fraction = quick / torch.where(combined > 0, combined, 1)
        quick = outlet * torch.where(combined > 0, fraction, 1)
        base = outlet - quick

    # 融雪属于内部转移。水量闭合只核算蒸散、地表出流、地下出流及储量变化。
    snow = batch["pbm_fluxes"][:, 0] if variant == "pbm_snow" else fluxes[:, 0]
    return outlet, torch.stack((snow.double(), aet, quick, base), dim=-1)


class HybridHydroMoEModel(nn.Module):
    def __init__(self, config, station_count, window, variant):
        super().__init__()
        self.variant = variant
        self.feature_encoder = nn.Linear(len(DRIVERS), config.context_width)
        position = torch.arange(window, dtype=torch.float32).unsqueeze(1)
        frequencies = torch.exp(
            torch.arange(0, config.context_width, 2, dtype=torch.float32)
            * (-math.log(10000.0) / config.context_width)
        )
        positional = torch.zeros(window, config.context_width)
        positional[:, 0::2] = torch.sin(position * frequencies)
        positional[:, 1::2] = torch.cos(position * frequencies[:positional[:, 1::2].shape[1]])
        self.register_buffer("positional", positional, persistent=False)
        self.attention = nn.ModuleList(
            nn.MultiheadAttention(config.context_width, config.attention_heads, config.dropout, batch_first=True)
            for _ in range(config.attention_layers)
        )
        self.attention_norm = nn.ModuleList(
            nn.LayerNorm(config.context_width) for _ in range(config.attention_layers)
        )
        self.context_dropout = nn.Dropout(config.dropout)
        self.process_experts = nn.ModuleDict({
            process: nn.Sequential(
                nn.Linear(config.context_width, config.process_width), nn.ReLU(), nn.Dropout(config.dropout),
                nn.Linear(config.process_width, config.process_width), nn.ReLU(), nn.Dropout(config.dropout),
                nn.Linear(config.process_width, 1),
            )
            for process in PROCESSES if variant != f"pbm_{process}"
        })
        self.process_gates = nn.ModuleDict({
            process: ModuleGate(config, 1)
            for process in self.process_experts if variant != "nn_only"
        })
        self.regime_gate = ModuleGate(config, len(REGIMES))
        self.regime_experts = nn.ModuleList(
            nn.Sequential(
                nn.Linear(config.context_width + len(PROCESSES), config.regime_width),
                nn.ReLU(), nn.Dropout(config.dropout), nn.Linear(config.regime_width, 1),
            )
            for _ in REGIMES
        )
        self.station_embedding = nn.Embedding(station_count, config.station_embedding_width)
        self.calibration = nn.Sequential(
            nn.Linear(config.station_embedding_width + len(DRIVERS) + 2, config.calibration_width),
            nn.ReLU(),
            nn.Linear(config.calibration_width, config.calibration_width),
            nn.ReLU(),
            nn.Linear(config.calibration_width, 2),
        )
        for component in self.modules():
            if isinstance(component, nn.Linear):
                nn.init.xavier_uniform_(component.weight)
                nn.init.zeros_(component.bias)
        for gate in self.process_gates.values():
            nn.init.constant_(gate[-1].bias, config.gate_initial_bias)
        # 站点校准从单位倍率和零偏移开始。
        nn.init.zeros_(self.calibration[-1].weight)

    def encode_context(self, features):
        context = self.feature_encoder(features)
        context = context + self.positional.to(dtype=context.dtype)
        for attention, norm in zip(self.attention, self.attention_norm):
            attended, _ = attention(context, context, context, need_weights=False)
            context = norm(context + self.context_dropout(attended))
        return self.context_dropout(F.relu(context[:, -1]))

    def forward(self, batch):
        features = batch["features"]
        context = self.encode_context(features)
        fluxes, weights = [], []
        for index, process in enumerate(PROCESSES):
            physical = batch["pbm_fluxes"][:, index:index + 1].float()
            if process not in self.process_experts:
                fluxes.append(physical)
                weights.append(torch.ones_like(physical))
                continue
            neural = F.softplus(self.process_experts[process](context))
            if process not in self.process_gates:
                fluxes.append(neural)
                weights.append(torch.zeros_like(neural))
                continue
            alpha = self.process_gates[process](context).sigmoid()
            fluxes.append(torch.lerp(neural.float(), physical.float(), alpha.float()))
            weights.append(alpha)
        fluxes = torch.cat(fluxes, dim=-1)
        weights = torch.cat(weights, dim=-1)
        regimes = self.regime_gate(context).softmax(dim=-1)
        regime_input = torch.cat((fluxes, context), dim=-1)
        discharges = torch.cat([F.softplus(expert(regime_input)) for expert in self.regime_experts], dim=-1)
        base = (regimes * discharges).sum(dim=-1)
        stats = torch.stack((weights.mean(dim=-1), weights.std(dim=-1, unbiased=False)), dim=-1)
        calibration = torch.cat((self.station_embedding(batch["station"]), features[:, -1], stats), dim=-1)
        log_scale, shift = self.calibration(calibration).float().unbind(dim=-1)
        # 模型和损失使用原始径流单位，因此在此施加非负约束。
        runoff = F.relu(log_scale.tanh().exp() * base + shift)
        output = {"runoff": runoff, "fluxes": fluxes, "physical_weights": weights, "regime_weights": regimes}
        if self.variant != "nn_only":
            output["candidate_runoff"] = runoff
            output["candidate_fluxes"] = fluxes
            output["runoff"], output["fluxes"] = close_outlet_budget(runoff, fluxes, batch, self.variant)
        if "previous_features" in batch and self.process_gates:
            previous = self.encode_context(batch["previous_features"])
            deltas = torch.cat([
                weights[:, index:index + 1] - self.process_gates[p](previous).sigmoid()
                for index, p in enumerate(PROCESSES) if p in self.process_gates
            ], dim=-1)
            output["gate_delta"] = deltas
        return output


class RegionalLSTM(nn.Module):
    """在相同数据和评估期运行的 LSTM 对照。"""
    def __init__(self, config):
        super().__init__()
        self.lstm = nn.LSTM(len(DRIVERS), config.hidden_size, config.layers, batch_first=True)
        self.output = nn.Sequential(nn.Dropout(config.output_dropout), nn.Linear(config.hidden_size, 1))
        with torch.no_grad():
            for name, value in self.lstm.named_parameters():
                if name.startswith("bias_ih"):
                    value[config.hidden_size:2 * config.hidden_size].fill_(config.forget_bias)
                if name.startswith("bias_hh"):
                    value[config.hidden_size:2 * config.hidden_size].zero_()

    def forward(self, batch):
        sequence, _ = self.lstm(batch["features"])
        return {"runoff": F.softplus(self.output(sequence[:, -1]).squeeze(-1))}


class PBMOnly(nn.Module):
    def forward(self, batch):
        fluxes = batch["pbm_fluxes"]
        return {"runoff": fluxes[:, 2:].sum(dim=-1), "fluxes": fluxes}


def create_model(cfg, *, station_count):
    if cfg.variant == "lstm":
        return RegionalLSTM(cfg.lstm)
    if cfg.variant == "pbm_only":
        return PBMOnly()
    return HybridHydroMoEModel(cfg.model, station_count, cfg.training.window, cfg.variant)
