"""Reuse the validated packed prefill and decode-QDQ graph for the GLM32 probe."""
from collections import Counter
from contextlib import contextmanager
import importlib.util
from pathlib import Path
import time

import torch
import torch.nn.functional as F
import torch_npu

from hif8_lab.quantization import formats
from . import kv_quantization


@contextmanager
def accelerated_qdq():
    reference = formats.quantize_rows_rule
    old_kv = kv_quantization.quantize_rows_rule
    source = Path(__file__).with_name("hif8_tilelang_prefill.py")
    spec = importlib.util.spec_from_file_location("glm32_probe_packed_prefill", source)
    packed = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(packed)
    graphs, scalars = {}, {}
    report = {"calls": Counter(), "capture_seconds": 0.0,
              "packed_cache_info": lambda: packed._entry.cache_info()._asdict()}

    def scalar(value, device):
        key = (str(device), float(value))
        if key not in scalars:
            scalars[key] = torch.tensor(value, device=device, dtype=torch.float32)
        return scalars[key]

    def accelerated(x, scaling, alpha, center_mode, format, group_size=None, clip=1.0, amax_target=None):
        width, rows = x.shape[-1], x.shape[0]
        common = (format == "hif8" and x.dtype == torch.bfloat16 and group_size == 128
                  and clip == 1.0 and all(isinstance(v, (int, float)) for v in (scaling, alpha, center_mode)))
        if common and width in (6144, 23040) and rows > 16:
            stats = formats._last_group_stats(x, group_size, need_range=False)
            params = [torch.broadcast_to(scalar(v, x.device), (rows,)) for v in (scaling, alpha, center_mode)]
            center, scale = formats._scale_from_rule(stats, *params, format, amax_target)
            report["calls"]["packed_prefill"] += 1
            groups = x.numel() // group_size
            padded = 1 << (groups - 1).bit_length()
            if padded == groups:
                return packed.run(x, scale, center)
            values = F.pad(x.reshape(groups, group_size), (0, 0, 0, padded - groups))
            scales = F.pad(scale.reshape(-1), (0, padded - groups), value=1.0)
            centers = F.pad(center.reshape(-1), (0, padded - groups))
            return packed.run(values, scales, centers)[:groups].reshape(x.shape)
        decode = common and ((width in (6144, 23040) and rows <= 8) or (width == 128 and rows <= 16))
        if not decode:
            report["calls"]["eager"] += 1
            return reference(x, scaling, alpha, center_mode, format, group_size, clip=clip, amax_target=amax_target)
        key = (str(x.device), torch.npu.current_stream(x.device).npu_stream, tuple(x.shape),
               tuple(x.stride()), scaling, alpha, center_mode, amax_target)
        if key not in graphs:
            started = time.monotonic()
            with torch.npu.device(x.device):
                with torch.inference_mode(False), torch.no_grad():
                    static = x.clone()
                    stream = torch.npu.Stream(device=x.device)
                    with torch.npu.stream(stream):
                        for _ in range(2):
                            reference(static, scaling, alpha, center_mode, format, group_size, clip=clip, amax_target=amax_target)
                    stream.synchronize()
                    graph = torch_npu.npu.NPUGraph()
                    with torch.npu.graph(graph, stream=stream):
                        output = reference(static, scaling, alpha, center_mode, format, group_size, clip=clip, amax_target=amax_target)
                    stream.synchronize()
            graphs[key] = (static, graph, output, stream)
            report["capture_seconds"] += time.monotonic() - started
            report["calls"]["captures"] += 1
        static, graph, output, _ = graphs[key]
        with torch.npu.device(x.device):
            static.copy_(x)
            graph.replay()
            result = output.clone()
        report["calls"]["replays"] += 1
        return result

    def select(fn):
        formats.quantize_rows_rule = fn
        kv_quantization.quantize_rows_rule = fn

    try:
        yield report, reference, accelerated, select
    finally:
        formats.quantize_rows_rule = reference
        kv_quantization.quantize_rows_rule = old_kv
        for static, graph, _, _ in graphs.values():
            with torch.npu.device(static.device):
                torch.npu.synchronize(static.device)
                graph.reset()
        graphs.clear()
