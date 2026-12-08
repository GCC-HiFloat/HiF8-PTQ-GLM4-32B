"""Float32 statistics, nearest rounding (ties away), original compute dtype."""
from dataclasses import dataclass
from contextlib import contextmanager
from collections import Counter
import math
import os

import torch
import torch.nn.functional as F

MAX_VALUE = {"int8": 127.0, "fp8_e4m3": 448.0, "fp8_e5m2": 57344.0, "hif8": 32768.0}
_hif8_backend = os.environ.get("HIF8_BACKEND", "reference")
_kernel_calls = Counter()


@contextmanager
def hif8_backend(name):
    """Select the HIF8 execution backend and expose actual kernel coverage."""
    global _hif8_backend, _kernel_calls
    if name not in {"reference", "triton", "triton_batch8"}:
        raise ValueError(f"Unknown HIF8 backend: {name}")
    previous, calls = _hif8_backend, _kernel_calls
    _hif8_backend, _kernel_calls = name, Counter()
    try:
        yield _kernel_calls
    finally:
        _hif8_backend, _kernel_calls = previous, calls


def use_hif8_kernels(x, format):
    if _hif8_backend not in {"reference", "triton", "triton_batch8"}:
        raise ValueError(f"Unknown HIF8 backend: {_hif8_backend}")
    return format == "hif8" and x.device.type == "npu" and _hif8_backend != "reference"


@dataclass(frozen=True)
class QuantizationConfig:
    format: str = "none"
    scaling: str = "amax"
    weight_algorithm: str = "rtn"
    weight_granularity: str = "per_channel"
    weight_group_size: int = 128
    weight_selection: str = "amax"
    weight_scaling: str = "amax"
    weight_std_multiplier: float = math.sqrt(2)
    weight_asymmetric: bool = False
    weight_params: str | None = None
    weight_rows: str | None = None
    weight_search_rows: int = 32
    weight_search_shortlist: int = 3
    weight_search_sweeps: int = 2
    weight_fallback: str = "error"
    activation_granularity: str = "per_tensor"
    activation_group_size: int = 128
    activation_rule: str = "global"
    activation_rules: str | None = None
    activation_batch_mode: str = "shared"
    activation_mode: str = "symmetric"
    activation_statistics: str = "dynamic"
    activation_scaling: str = "amax"
    activation_std_multiplier: float = math.sqrt(2)
    activation_clip: float = 1.0
    weight_clip: float = 1.0
    weight_amax_target: float = 32768.0
    activation_amax_target: float = 32768.0
    attention_scaling: str = "none"
    attention_std_multiplier: float = 0.625
    allow_partial: bool = False
    smoothquant_alpha: float = 0.5
    gptq_damp: float = 0.01
    gptq_block_size: int = 128

    def __post_init__(self):
        if self.format not in {"none", *MAX_VALUE}:
            raise ValueError(f"Unknown format: {self.format}")
        if self.scaling not in {"amax", "smoothquant"} or self.weight_algorithm not in {"rtn", "gptq"} or self.activation_statistics != "dynamic":
            raise NotImplementedError("Supported: Amax/SmoothQuant, RTN/GPTQ, dynamic activation statistics")
        if not 0 <= self.smoothquant_alpha <= 1 or self.gptq_damp <= 0 or self.gptq_block_size < 1:
            raise ValueError("Invalid smoothing alpha or GPTQ damping/block size")
        if self.weight_granularity not in {"per_tensor", "per_channel", "per_output_channel", "per_group"}:
            raise ValueError(f"Unknown weight granularity: {self.weight_granularity}")
        if self.activation_granularity not in {"per_tensor", "per_channel", "per_token", "per_group"}:
            raise ValueError(f"Unknown activation granularity: {self.activation_granularity}")
        if self.weight_selection not in {"amax", "weight_mse", "output_mse"}:
            raise ValueError(f"Unknown weight selection: {self.weight_selection}")
        if self.weight_scaling not in {"amax", "std"}:
            raise ValueError(f"Unknown weight scaling: {self.weight_scaling}")
        if not math.isfinite(self.weight_std_multiplier) or self.weight_std_multiplier <= 0:
            raise ValueError("Weight standard-deviation multiplier must be finite and positive")
        if self.weight_scaling != "amax" and self.weight_granularity != "per_group":
            raise NotImplementedError("Weight std scaling currently supports per-group weights only")
        if self.weight_selection != "amax" and self.format != "hif8":
            raise ValueError("Offline weight search is defined for HIF8 only")
        if self.weight_selection != "amax" and self.weight_granularity not in {"per_channel", "per_output_channel", "per_group"}:
            raise ValueError("Offline weight search needs per-output-channel or per-group weights")
        if self.activation_rule == "calibrated" and self.activation_granularity not in {"per_token", "per_group"}:
            raise ValueError("Calibrated activation rules are per-token or per-group")
        if self.weight_fallback not in {"error", "amax"}:
            raise ValueError(f"Unknown weight fallback: {self.weight_fallback}")
        if self.activation_rule not in {"global", "calibrated"}:
            raise ValueError(f"Unknown activation rule: {self.activation_rule}")
        if self.weight_granularity == "per_group" and self.weight_group_size < 1:
            raise ValueError("Per-group weight quantization needs a positive group size")
        if self.activation_granularity == "per_group" and self.activation_group_size < 1:
            raise ValueError("Per-group activation quantization needs a positive group size")
        if self.activation_mode not in {"symmetric", "asymmetric"}:
            raise ValueError(f"Unknown activation mode: {self.activation_mode}")
        if self.activation_batch_mode not in {"shared", "per_sample"}:
            raise ValueError(f"Unknown activation batch mode: {self.activation_batch_mode}")
        if self.activation_granularity in {"per_token", "per_group"} and self.activation_batch_mode == "per_sample":
            raise ValueError("Per-token/group activation statistics are already sample independent; use shared batching")
        if self.activation_scaling not in {"amax", "std"} or self.attention_scaling not in {"none", "amax", "std"}:
            raise ValueError("Unknown activation or attention scaling")
        if any(not math.isfinite(v) or v <= 0 for v in (self.activation_std_multiplier, self.attention_std_multiplier)):
            raise ValueError("Standard-deviation multipliers must be finite and positive")
        if not 0 < self.activation_clip <= 1 or not 0 < self.weight_clip <= 1:
            raise ValueError("Clip ratios must be in (0, 1]")
        for side in ("weight", "activation"):
            target = getattr(self, f"{side}_amax_target")
            if not math.isfinite(target) or not 0 < target <= 32768:
                raise ValueError("Amax target must be finite and in (0, 32768]")
            if target != 32768 and (self.format != "hif8" or getattr(self, f"{side}_granularity") != "per_group"):
                raise NotImplementedError("Custom Amax targets are HIF8 per-group only")
        if self.weight_amax_target != 32768 and (self.weight_algorithm != "rtn" or self.weight_selection != "amax" or self.scaling != "amax" or self.weight_clip != 1):
            raise NotImplementedError("Custom weight target requires unclipped plain RTN Amax")
        if self.activation_amax_target != 32768 and (self.activation_scaling != "amax" or self.activation_mode != "symmetric" or self.activation_rule != "global" or self.activation_clip != 1):
            raise NotImplementedError("Custom activation target requires unclipped symmetric global Amax")
        if self.attention_scaling != "none" and self.format == "none":
            raise ValueError("Attention quantization requires a numeric format")


@torch.no_grad()
def round_format(x: torch.Tensor, format: str) -> torch.Tensor:
    """Round already-scaled float32 values; saturate to the finite range."""
    maximum = MAX_VALUE[format]
    if format == "hif8":
        if x.device.type != "npu":
            raise ValueError("HiF8 execution requires an NPU")
        from .hif8_kernels import round_values
        _kernel_calls["round_values"] += 1
        return round_values(x.float())
    x = x.float().clamp(-maximum, maximum)
    magnitude = x.abs()
    if format == "int8":
        return x.sign() * torch.floor(magnitude + 0.5)
    mantissa, min_exponent = (3, -6) if format == "fp8_e4m3" else (2, -14)
    # Extract the FP32 exponent; clamp zero/subnormals to the format's minimum.
    exponent = (magnitude.contiguous().view(torch.int32) >> 23) - 127
    step = torch.ldexp(torch.ones_like(magnitude), exponent.clamp_min(min_exponent) - mantissa)
    return x.sign() * (torch.floor(magnitude / step + 0.5) * step).clamp_max(maximum)


def _last_group_stats(values, group_size, *, need_range):
    """Reduce the last axis in fixed groups; tail groups count only real elements."""
    channels = values.shape[-1]
    groups = (channels + group_size - 1) // group_size
    rows = values.reshape(-1, channels).float()
    if groups * group_size != channels:
        rows = F.pad(rows, (0, groups * group_size - channels))
    blocks = rows.view(-1, groups, group_size)
    count = torch.full((groups,), float(group_size), device=values.device, dtype=torch.float32)
    count[-1] = channels - (groups - 1) * group_size
    count = count.view(1, groups, 1)
    valid = torch.arange(groups * group_size, device=values.device).view(1, groups, group_size) < channels
    mean = blocks.sum(-1, keepdim=True) / count
    variance = (blocks - mean).masked_fill(~valid, 0).square().sum(-1, keepdim=True) / count
    stats = {"mean": mean.view(-1, groups), "variance": variance.view(-1, groups),
             "amax": blocks.abs().amax(-1).view(-1, groups)}
    if need_range:
        stats["minimum"] = blocks.masked_fill(~valid, float("inf")).amin(-1).view(-1, groups)
        stats["maximum"] = blocks.masked_fill(~valid, -float("inf")).amax(-1).view(-1, groups)
    return stats


def _fixed_group_qdq(x, scale, center, group_size, format):
    """Apply already-computed [rows, groups] parameters and restore the input shape."""
    channels = x.shape[-1]
    groups = scale.shape[1]
    rows = x.reshape(-1, channels).float()
    padding = groups * group_size - channels
    if padding:
        rows = F.pad(rows, (0, padding))
    scale = scale.repeat_interleave(group_size, dim=1)
    center = center.repeat_interleave(group_size, dim=1) if torch.is_tensor(center) else center
    reconstructed = round_format((rows - center) / scale, format) * scale + center
    if padding:
        reconstructed = reconstructed[:, :channels]
    return reconstructed.reshape(x.shape).to(x.dtype)


def _scale_from_rule(stats, scaling, alpha, center_mode, format, amax_target=None):
    """Turn per-row/per-group statistics and a calibrated rule into scale/center."""
    center = torch.where(center_mode.view(-1, 1) > 0.5, stats["mean"], torch.zeros_like(stats["mean"]))
    standard = alpha.view(-1, 1) * stats["variance"].sqrt()
    target = MAX_VALUE[format] if amax_target is None else amax_target
    scale = torch.where(scaling.view(-1, 1) > 0.5, standard, stats["amax"] / target)
    scale = torch.where(scale > 0, scale, (stats["mean"] - center).abs() / MAX_VALUE[format])
    return center, torch.where(scale > 0, scale, torch.ones_like(scale))


def quantize_rows_rule(x, scaling, alpha, center_mode, format, group_size=None, clip: float = 1.0, amax_target=None):
    """Online fast path: per-row (or per-row-group) reduction followed by QDQ.

    scaling/alpha/center_mode are per-row tensors or scalars; center_mode 1 means mean.
    """
    rows, channels = x.shape[0], x.shape[-1]
    group_size = channels if group_size is None else group_size
    scaling = torch.broadcast_to(torch.as_tensor(scaling, device=x.device), (rows,)).float()
    alpha = torch.broadcast_to(torch.as_tensor(alpha, device=x.device), (rows,)).float()
    center_mode = torch.broadcast_to(torch.as_tensor(center_mode, device=x.device), (rows,)).float()
    stats = _last_group_stats(x, group_size, need_range=False)
    center, scale = _scale_from_rule(stats, scaling, alpha, center_mode, format, amax_target)
    if clip != 1.0:
        scale = scale * clip
    if use_hif8_kernels(x, format):
        from . import hif8_kernels as kernels
        if group_size == channels:
            _kernel_calls["token_qdq"] += 1
            return kernels.row_qdq(x, scale, center)
        _kernel_calls["group_qdq"] += 1
        return kernels.group_qdq(x, scale, center, group_size)
    return _fixed_group_qdq(x, scale, center, group_size, format)


def _std_parameters(mean, variance, format, multiplier, asymmetric):
    center = mean if asymmetric else 0.0
    if use_hif8_kernels(mean, format):
        from .hif8_kernels import std_scale
        _kernel_calls["std_scale"] += 1
        return center, std_scale(mean, variance, multiplier, asymmetric)
    scale = variance.clamp_min(0).sqrt() * multiplier
    scale = torch.where(scale > 0, scale, (mean - center).abs() / MAX_VALUE[format])
    return center, torch.where(scale > 0, scale, torch.ones_like(scale))


@torch.no_grad()
def fake_quantize(x: torch.Tensor, format: str, granularity: str, *, axis: int, asymmetric: bool = False,
                  scaling: str = "amax", std_multiplier: float = math.sqrt(2), valid_mask=None,
                  group_size: int | None = None, rule=None, clip: float = 1.0, amax_target=None) -> torch.Tensor:
    """Quantize with an explicit axis contract.

    per_channel keeps the legacy meaning: reduce every axis except `axis` (activations
    therefore reduce over tokens). per_token reduces only the last axis, one row per
    token. per_group reduces the last axis in fixed groups. Optional mask excludes
    entries from statistics and reconstructs them as zero (legacy per_channel only).
    """
    if format not in MAX_VALUE or granularity not in {"per_tensor", "per_channel", "per_token", "per_group"}:
        raise ValueError("Unsupported format or granularity")
    if not 0 < clip <= 1:
        raise ValueError("Clip ratio must be in (0, 1]")
    if amax_target is not None:
        if not math.isfinite(amax_target) or not 0 < amax_target <= MAX_VALUE[format]:
            raise ValueError("Invalid Amax target")
        if format != "hif8" or granularity != "per_group" or asymmetric or rule is not None or scaling != "amax" or clip != 1:
            raise NotImplementedError("Amax targets are only supported for unclipped symmetric HIF8 per-group Amax")
    if rule is not None and clip != 1.0:
        raise NotImplementedError("Clip is not wired into the calibrated-rule path")
    if scaling != "amax" and clip != 1.0:
        raise NotImplementedError("Clip is only wired into the amax path")
    if not x.is_floating_point() or x.numel() == 0 or x.ndim == 0:
        raise ValueError("Expected a nonempty floating-point tensor with at least one dimension")
    if not -x.ndim <= axis < x.ndim:
        raise ValueError("Channel axis is out of range")
    if granularity in {"per_token", "per_group"}:
        if axis % x.ndim != x.ndim - 1:
            raise ValueError("Per-token/per-group quantization reduces the last axis")
        if valid_mask is not None:
            raise ValueError("Per-token/per-group quantization does not accept a padded-row mask")
        if granularity == "per_group" and not group_size:
            raise ValueError("Per-group quantization needs a positive group size")
        width = x.shape[-1] if granularity == "per_token" else group_size
        rows = x.reshape(-1, x.shape[-1])
        if rule is not None:
            rule_scaling, rule_alpha, rule_center = rule
            return quantize_rows_rule(rows, rule_scaling, rule_alpha, rule_center, format,
                                      None if granularity == "per_token" else width).reshape(x.shape)
        if scaling == "amax" and asymmetric:
            stats = _last_group_stats(rows, width, need_range=True)
            lower, upper = stats["minimum"].clamp_max(0), stats["maximum"].clamp_min(0)
            center, scale = (upper + lower) / 2, (upper - lower) / (2 * MAX_VALUE[format]) * clip
            scale = torch.where(scale > 0, scale, torch.ones_like(scale))
            return _fixed_group_qdq(x, scale, center, width, format)
        return quantize_rows_rule(
            rows, 0.0 if scaling == "amax" else 1.0,
            1.0 if scaling == "amax" else std_multiplier,
            1.0 if asymmetric else 0.0, format, None if granularity == "per_token" else width,
            clip=clip, amax_target=amax_target).reshape(x.shape)
    if (use_hif8_kernels(x, format) and scaling == "amax" and granularity == "per_channel"
            and axis % x.ndim == 0 and valid_mask is None and x.numel() // x.shape[0] <= 8192):
        from .hif8_kernels import row_range, row_qdq
        center, scale = row_range(x, asymmetric)
        scale = scale * clip
        _kernel_calls["row_range"] += 1
        _kernel_calls["row_qdq"] += 1
        return row_qdq(x, scale, center)
    values = x.float()
    dims = tuple(range(x.ndim)) if granularity == "per_tensor" else tuple(i for i in range(x.ndim) if i != axis % x.ndim)
    if valid_mask is not None:
        valid_mask = torch.broadcast_to(valid_mask, values.shape)
        values = torch.where(valid_mask, values, 0.0)
    if scaling == "std":
        if not dims:
            mean, variance = values.contiguous(), torch.zeros_like(values)
        elif valid_mask is None:
            variance, mean = torch.var_mean(values, dim=dims, correction=0, keepdim=True)
        else:
            count = valid_mask.sum(dims, keepdim=True).clamp_min(1)
            mean = values.sum(dims, keepdim=True) / count
            variance = torch.where(valid_mask, (values - mean).square(), 0.0).sum(dims, keepdim=True) / count
        if (_hif8_backend == "triton_batch8" and use_hif8_kernels(x, format) and valid_mask is None
                and (granularity == "per_tensor" or axis % x.ndim in {0, x.ndim - 1})):
            from .hif8_kernels import std_qdq
            layout = 0 if granularity == "per_tensor" or axis % x.ndim == 0 else 1
            _kernel_calls["std_qdq"] += 1
            return std_qdq(x, mean, variance, std_multiplier, asymmetric, layout=layout, axis=axis % x.ndim)
        center, scale = _std_parameters(mean, variance, format, std_multiplier, asymmetric)
    elif scaling != "amax":
        raise ValueError(f"Unknown scaling: {scaling}")
    elif asymmetric:
        minimum = (values.amin(dims, keepdim=True) if dims else values).clamp_max(0)
        maximum = (values.amax(dims, keepdim=True) if dims else values).clamp_min(0)
        center = minimum / 2 + maximum / 2
        radius = maximum / 2 - minimum / 2
    else:
        center = 0.0
        radius = values.abs().amax(dims, keepdim=True) if dims else values.abs()
    if scaling == "amax":
        scale = radius / MAX_VALUE[format]
        scale = torch.where(scale > 0, scale, torch.ones_like(scale)) * clip
    if use_hif8_kernels(x, format):
        from . import hif8_kernels as kernels
        if valid_mask is not None and granularity == "per_channel" and axis % x.ndim == 0:
            _kernel_calls["masked_row_qdq"] += 1
            return kernels.masked_row_qdq(x, scale, center, valid_mask)
        if valid_mask is None:
            if granularity == "per_tensor":
                _kernel_calls["scalar_qdq"] += 1
                return kernels.scalar_qdq(x, scale, center)
            if axis % x.ndim == 0:
                _kernel_calls["row_qdq"] += 1
                return kernels.row_qdq(x, scale, center)
            _kernel_calls["channel_qdq"] += 1
            return kernels.channel_qdq(x, scale, center, axis % x.ndim)
        _kernel_calls["masked_reference_reconstruction"] += 1
    reconstructed = round_format((values - center) / scale, format) * scale + center
    if valid_mask is not None:
        reconstructed = torch.where(valid_mask, reconstructed, 0.0)
    return reconstructed.to(x.dtype)


@torch.no_grad()
def fake_quantize_grouped(x, format, granularity, groups, slots, group_shape, *, asymmetric=False,
                          scaling="amax", std_multiplier=math.sqrt(2), group_size=None, rules=None):
    """Quantize sorted expert inputs, retaining each expert's independent range.

    Per-token/group statistics never pad across tokens. `rules` maps per-expert
    arrays {scaling, alpha, center} to the expert id of each real token row.
    """
    values = x.float()
    if granularity in {"per_token", "per_group"}:
        if rules is not None:
            expert_scaling = rules["scaling"][groups].float()
            expert_alpha = rules["alpha"][groups].float()
            expert_center = rules["center"][groups].float()
        else:
            expert_scaling = torch.full((values.shape[0],), 0.0 if scaling == "amax" else 1.0, device=values.device)
            expert_alpha = torch.full((values.shape[0],), 1.0 if scaling == "amax" else std_multiplier, device=values.device)
            expert_center = torch.full((values.shape[0],), 1.0 if asymmetric else 0.0, device=values.device)
        return quantize_rows_rule(x, expert_scaling, expert_alpha, expert_center, format,
                                  None if granularity == "per_token" else group_size).to(x.dtype)

    experts, capacity = group_shape

    def extreme(data, reduction):
        if granularity == "per_tensor":
            data = getattr(data, reduction)(-1, keepdim=True)
        padded = data.new_zeros(experts * capacity, data.shape[-1])
        padded.index_copy_(0, slots, data)
        return getattr(padded.view(experts, capacity, -1), reduction)(1)

    if scaling == "std":
        def grouped_sum(data):
            padded = data.new_zeros(experts * capacity, data.shape[-1])
            padded.index_copy_(0, slots, data)
            return padded.view(experts, capacity, -1).sum(1)

        count = grouped_sum(values.new_ones(values.shape[0], 1)).clamp_min(1)
        if granularity == "per_tensor":
            token_variance, token_mean = torch.var_mean(values, dim=-1, correction=0, keepdim=True)
            mean = grouped_sum(token_mean) / count
            variance = grouped_sum(token_variance + (token_mean - mean[groups]).square()) / count
        else:
            mean = grouped_sum(values) / count
            variance = grouped_sum((values - mean[groups]).square()) / count
        center, scale = _std_parameters(mean, variance, format, std_multiplier, asymmetric)
    elif scaling != "amax":
        raise ValueError(f"Unknown scaling: {scaling}")
    elif asymmetric:
        minimum = extreme(values, "amin").clamp_max(0)
        maximum = extreme(values, "amax").clamp_min(0)
        center = minimum / 2 + maximum / 2
        radius = maximum / 2 - minimum / 2
    else:
        center = 0.0
        radius = extreme(values.abs(), "amax")
    if scaling == "amax":
        scale = radius / MAX_VALUE[format]
        scale = torch.where(scale > 0, scale, torch.ones_like(scale))
    if use_hif8_kernels(x, format):
        from .hif8_kernels import expert_qdq
        _kernel_calls["expert_qdq"] += 1
        return expert_qdq(x, scale, center, groups, granularity == "per_channel")
    center = center[groups] if asymmetric else center
    scale = scale[groups]
    reconstructed = round_format((values - center) / scale, format) * scale + center
    return reconstructed.to(x.dtype)
