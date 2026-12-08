"""Process-local QDQ overhead reduction; preserve the existing quantization formula."""
from collections import Counter
from contextlib import contextmanager
from functools import lru_cache

import torch

from hif8_lab.quantization import formats
from . import kv_quantization


@contextmanager
def fast_reference():
    original_stats = formats._last_group_stats
    original_rule = formats.quantize_rows_rule
    original_kv_rule = kv_quantization.quantize_rows_rule
    counts = Counter()

    @lru_cache(maxsize=256)
    def scalar(device, value):
        with torch.inference_mode(False), torch.no_grad():
            return torch.tensor(value, device=device, dtype=torch.float32)

    def stats(values, group_size, *, need_range):
        channels = values.shape[-1]
        if channels % group_size:
            counts["tail_stats"] += 1
            return original_stats(values, group_size, need_range=need_range)
        counts["complete_stats"] += 1
        groups = channels // group_size
        rows = values.reshape(-1, channels).float()
        blocks = rows.view(-1, groups, group_size)
        mean = blocks.sum(-1, keepdim=True) / group_size
        variance = (blocks - mean).square().sum(-1, keepdim=True) / group_size
        result = {"mean": mean.view(-1, groups), "variance": variance.view(-1, groups),
                  "amax": blocks.abs().amax(-1).view(-1, groups)}
        if need_range:
            result["minimum"] = blocks.amin(-1).view(-1, groups)
            result["maximum"] = blocks.amax(-1).view(-1, groups)
        return result

    def rule(x, scaling, alpha, center_mode, format, group_size=None, clip=1.0, amax_target=None):
        rows, channels = x.shape[0], x.shape[-1]
        group_size = channels if group_size is None else group_size

        def parameter(value):
            if isinstance(value, (int, float)):
                return scalar(x.device, float(value))
            return torch.as_tensor(value, device=x.device)

        scaling = torch.broadcast_to(parameter(scaling), (rows,)).float()
        alpha = torch.broadcast_to(parameter(alpha), (rows,)).float()
        center_mode = torch.broadcast_to(parameter(center_mode), (rows,)).float()
        measured = formats._last_group_stats(x, group_size, need_range=False)
        center, scale = formats._scale_from_rule(measured, scaling, alpha, center_mode, format, amax_target)
        if clip != 1.0:
            scale = scale * clip
        if formats.use_hif8_kernels(x, format):
            from hif8_lab.quantization import hif8_kernels as kernels
            if group_size == channels:
                formats._kernel_calls["token_qdq"] += 1
                return kernels.row_qdq(x, scale, center)
            formats._kernel_calls["group_qdq"] += 1
            return kernels.group_qdq(x, scale, center, group_size)
        return formats._fixed_group_qdq(x, scale, center, group_size, format)

    formats._last_group_stats = stats
    formats.quantize_rows_rule = rule
    kv_quantization.quantize_rows_rule = rule
    try:
        yield counts
    finally:
        formats._last_group_stats = original_stats
        formats.quantize_rows_rule = original_rule
        kv_quantization.quantize_rows_rule = original_kv_rule
