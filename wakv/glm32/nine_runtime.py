"""Experiment-local execution adapters; retain frozen floating-center QDQ."""
from collections import Counter
from contextlib import ExitStack, contextmanager
import time

import torch
import torch.nn.functional as F

from hif8_lab.models.glm4_graph import DecodeGraph
from hif8_lab.quantization import formats
from ..fast_reference import fast_reference
from ..graph_qdq import accelerated_qdq
from ..kv_quantization import quantize_heads
from ..model import memory, sync
from .nine_kv import quantized_kv


class Runtime:
    def __init__(self, model, rules):
        self.model, self.rules = model, rules
        self.enabled, self.in_segment = False, False
        self.calls, self.scalars = Counter(), {}
        self.decode = DecodeGraph(model)
        replay = self.decode.replay

        def replay_segment(*args, **kwargs):
            before = self.in_segment
            self.in_segment = True
            try:
                return replay(*args, **kwargs)
            finally:
                self.in_segment = before

        self.decode.replay = replay_segment

    def __enter__(self):
        self.stack = ExitStack()
        self.stack.enter_context(fast_reference())
        _, self.reference, self.small_graph, self.select = self.stack.enter_context(accelerated_qdq())
        from .. import hif8_tilelang_prefill
        self.packed = hif8_tilelang_prefill
        self.select(self.rule)
        return self

    def __exit__(self, *args):
        return self.stack.__exit__(*args)

    def scalar(self, value, device, rows):
        key = (str(device), float(value))
        if key not in self.scalars:
            with torch.inference_mode(False), torch.no_grad():
                self.scalars[key] = torch.tensor(value, device=device, dtype=torch.float32)
        return self.scalars[key].expand(rows)

    def rule(self, x, scaling, alpha, center_mode, format, group_size=None, clip=1.0, amax_target=None):
        args = (x, scaling, alpha, center_mode, format, group_size)
        if not self.enabled:
            return self.reference(*args, clip=clip, amax_target=amax_target)
        if (format == "hif8" and x.dtype == torch.bfloat16 and group_size == 128 and clip == 1.0
                and x.shape[-1] in (128, 6144, 23040) and x.shape[0] > 16
                and all(isinstance(v, (int, float)) for v in (scaling, alpha, center_mode))):
            stats = formats._last_group_stats(x, group_size, need_range=False)
            params = [self.scalar(v, x.device, x.shape[0]) for v in (scaling, alpha, center_mode)]
            center, scale = formats._scale_from_rule(stats, *params, format, amax_target)
            groups = x.numel() // 128
            padded = 1 << (groups - 1).bit_length()
            values = F.pad(x.reshape(groups, 128), (0, 0, 0, padded - groups))
            scales = F.pad(scale.reshape(-1), (0, padded - groups), value=1.0)
            centers = F.pad(center.reshape(-1), (0, padded - groups))
            y = self.packed.run(values, scales, centers)[:groups]
            normalized = (x.reshape(groups, 128).float() - center.reshape(-1, 1)) / scale.reshape(-1, 1)
            y = torch.where(normalized.abs() < 2.0**-23, center.reshape(-1, 1).to(x.dtype), y)
            self.calls["packed_with_zero_guard"] += 1
            return y.reshape(x.shape)
        self.calls["segment_reference" if self.in_segment else "small_graph_or_reference"] += 1
        fn = self.reference if self.in_segment else self.small_graph
        return fn(*args, clip=clip, amax_target=amax_target)

    @contextmanager
    def execution(self, enabled, *, generation=False, audit=None):
        previous, self.enabled = self.enabled, enabled
        with ExitStack() as stack:
            if generation and enabled:
                stack.enter_context(self.decode.install())

            def kv(x, rule, layer, kind):
                if generation and enabled and x.shape[0] == 16 and x.shape[-2] == 1:
                    return self.decode.replay(("kv", layer, kind), lambda v: quantize_heads(v, rule), (x,))[0]
                return quantize_heads(x, rule)

            report = stack.enter_context(quantized_kv(self.model, self.rules, quantizer=kv, audit=audit)) if self.rules else None
            try:
                yield report
            finally:
                self.enabled = previous

    def generate(self, lm, original, context, max_length, stop, **kwargs):
        if context.shape[0] == 16 and context.shape[1] > 1024:
            parts = []
            for offset in (0, 8):
                options = {k: v[offset:offset+8] if torch.is_tensor(v) and v.ndim and v.shape[0] == 16 else v
                           for k, v in kwargs.items()}
                parts.append(self.generate(lm, original, context[offset:offset+8], max_length, stop, **options))
            width = max(v.shape[1] for v in parts)
            return torch.cat([F.pad(v, (0, width-v.shape[1]), value=lm.tokenizer.pad_token_id) for v in parts])
        if self.enabled:
            self.decode.warmup(lambda ids, **opts: original(lm, ids, **opts), context,
                               dict(kwargs, do_sample=False))
        sync()
        begin = time.monotonic()
        result = original(lm, context, max_length, stop, **kwargs)
        sync()
        lm.generation_batches.append({"shape": list(context.shape), "seconds": time.monotonic()-begin,
                                      "steps": result.shape[1]-context.shape[1],
                                      "capped": result.shape[1] >= max_length, "memory": memory()})
        print("GENERATION_BATCH", lm.generation_batches[-1], flush=True)
        return result
