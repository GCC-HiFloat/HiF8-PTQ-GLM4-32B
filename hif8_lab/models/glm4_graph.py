"""Optional GLM4 batch16 decode graphs; cache growth and attention stay eager."""
from collections import Counter
from contextlib import contextmanager
import time
from types import MethodType

import torch
from transformers import __version__ as transformers_version
from transformers.models.glm4 import modeling_glm4 as upstream

from .kv_cache import quantize_token_heads


class DecodeGraph:
    def __init__(self, model):
        self.model = model
        self.entries = {}
        self.warmed = set()
        self.frozen = True
        self.report = {"mode": "packed_fused_graph", "decode_batch_size": 16,
                       "calls": Counter(), "cold_seconds": 0.0, "warmup_seconds": 0.0,
                       "warmup_forwards": 0, "scope": "model_device_stream_signature",
                       "fallback": "prefill, non-batch16, or unwarmed signature stays eager"}

    def replay(self, name, fn, tensors, keepalive=()):
        device = tensors[0].device
        with torch.npu.device(device):
            current = torch.npu.current_stream(device)
            key = (name, device, current.npu_stream,
                   tuple((tuple(x.shape), tuple(x.stride()), x.dtype) for x in tensors))
            if key not in self.entries:
                if self.frozen:
                    self.report["calls"]["unwarmed_fallback"] += 1
                    result = fn(*tensors)
                    return result if isinstance(result, tuple) else (result,)
                begin = time.perf_counter()
                with torch.inference_mode(False), torch.no_grad():
                    static = tuple(x.clone() for x in tensors)
                    stream = torch.npu.Stream(device=device)
                    stream.wait_stream(current)
                    with torch.npu.stream(stream):
                        for _ in range(2):
                            fn(*static)
                    stream.synchronize()
                    graph = torch.npu.NPUGraph()
                    with torch.npu.graph(graph, stream=stream):
                        result = fn(*static)
                outputs = result if isinstance(result, tuple) else (result,)
                self.entries[key] = static, outputs, graph, stream, tuple(keepalive)
                self.report["calls"]["captures"] += 1
                self.report["cold_seconds"] += time.perf_counter() - begin
            static, outputs, graph, _, _ = self.entries[key]
            for dst, src in zip(static, tensors, strict=True):
                dst.copy_(src)
            graph.replay()
            self.report["calls"]["kv_replays" if name[0] == "kv" else "segment_replays"] += 1
            return tuple(y.clone() for y in outputs)

    def quantize_kv(self, x, format, scaling, std_multiplier, group_size=None):
        if (torch.is_grad_enabled() or x.device.type != "npu" or x.dtype != torch.bfloat16
                or x.shape[0] != 16 or x.shape[-2] != 1 or format != "hif8"):
            self.report["calls"]["kv_eager"] += 1
            return quantize_token_heads(x, format, scaling, std_multiplier, group_size)
        result, = self.replay(
            ("kv", format, scaling, std_multiplier, group_size),
            lambda value: quantize_token_heads(value, format, scaling, std_multiplier, group_size), (x,))
        return result

    def warmup(self, generate, context, generation_kwargs):
        if context.shape[0] != 16 or context.device.type != "npu":
            return
        key = context.device, torch.npu.current_stream(context.device).npu_stream
        if key in self.warmed:
            return
        if generation_kwargs.get("do_sample", False) or generation_kwargs.get("past_key_values") is not None:
            raise ValueError("packed_fused_graph supports fresh-cache greedy generation")
        options = dict(generation_kwargs)
        options.pop("max_new_tokens", None)
        options.update(min_new_tokens=3)
        begin = time.perf_counter()
        forwards = []
        handle = self.model.register_forward_hook(lambda *args: forwards.append(1))
        self.frozen = False
        try:
            with torch.no_grad():
                generate(context, max_length=context.shape[1] + 3, stop=[], **options)
            for device in {entry[1] for entry in self.entries}:
                torch.npu.synchronize(device)
            self.warmed.add(key)
        finally:
            self.frozen = True
            handle.remove()
            self.report["warmup_forwards"] += len(forwards)
            self.report["warmup_seconds"] += time.perf_counter() - begin

    @staticmethod
    def prefix(layer, x, cos, sin):
        attention = layer.self_attn
        h = layer.input_layernorm(x)
        shape = (*h.shape[:-1], -1, attention.head_dim)
        q = attention.q_proj(h).view(shape).transpose(1, 2)
        k = attention.k_proj(h).view(shape).transpose(1, 2)
        v = attention.v_proj(h).view(shape).transpose(1, 2)
        q, k = upstream.apply_rotary_pos_emb(q, k, cos, sin)
        return q, k, v

    @staticmethod
    def tail(layer, residual, attended):
        h = layer.self_attn.o_proj(attended)
        h = residual + layer.post_self_attn_layernorm(h)
        return h + layer.post_mlp_layernorm(layer.mlp(layer.post_attention_layernorm(h)))

    @contextmanager
    def install(self):
        if transformers_version.split(".")[:2] != ["5", "0"]:
            raise ValueError("packed_fused_graph requires Transformers 5.0")
        if self.model.training or self.model.config.model_type != "glm4":
            raise ValueError("packed_fused_graph requires an eval-mode GLM4 model")
        layers = [m for m in self.model.modules() if isinstance(m, upstream.Glm4DecoderLayer)]
        if not layers or any(layer.self_attn.config._attn_implementation != "eager"
                             or getattr(layer.self_attn, "_hif8_quarot", False) for layer in layers):
            raise ValueError("packed_fused_graph requires eager GLM4 attention without QuaRot")
        if hasattr(self.model, "_hif8_decode_graph"):
            raise RuntimeError("Decode graph acceleration is already active")
        saved = []

        def bind(module, wrapper):
            attr = "_old_forward" if hasattr(module, "_hf_hook") else "forward"
            original = getattr(module, attr)
            saved.append((module, attr, original))
            setattr(module, attr, MethodType(wrapper(original), module))

        def layer_wrapper(original):
            def forward(layer, hidden_states, attention_mask=None, position_ids=None,
                        past_key_values=None, use_cache=False, cache_position=None,
                        position_embeddings=None, **kwargs):
                if (torch.is_grad_enabled() or hidden_states.device.type != "npu"
                        or hidden_states.dtype != torch.bfloat16 or hidden_states.shape[:2] != (16, 1)
                        or position_embeddings is None or kwargs.get("output_attentions", False)):
                    self.report["calls"]["layer_eager"] += 1
                    return original(hidden_states, attention_mask=attention_mask, position_ids=position_ids,
                                    past_key_values=past_key_values, use_cache=use_cache,
                                    cache_position=cache_position, position_embeddings=position_embeddings, **kwargs)
                cos, sin = position_embeddings
                retained = tuple(m._hif8_activation_qdq for m in layer.modules()
                                 if hasattr(m, "_hif8_activation_qdq"))
                qkv = self.replay(("qkv", layer.self_attn.layer_idx),
                                  lambda x, c, s: self.prefix(layer, x, c, s),
                                  (hidden_states, cos, sin), retained)
                attended, _ = layer.self_attn(
                    hidden_states=hidden_states, position_embeddings=position_embeddings,
                    attention_mask=attention_mask, past_key_values=past_key_values,
                    cache_position=cache_position, position_ids=position_ids,
                    use_cache=use_cache, _graph_qkv=qkv, **kwargs)
                result, = self.replay(("tail", layer.self_attn.layer_idx),
                                     lambda x, a: self.tail(layer, x, a), (hidden_states, attended), retained)
                self.report["calls"]["decode_layers"] += 1
                self.report["calls"]["logical_activation_qdq"] += len(retained)
                return result
            return forward

        def attention_wrapper(original):
            def forward(module, hidden_states, position_embeddings=None, attention_mask=None,
                        past_key_values=None, cache_position=None, _graph_qkv=None, **kwargs):
                if _graph_qkv is None:
                    return original(hidden_states, position_embeddings=position_embeddings,
                                    attention_mask=attention_mask, past_key_values=past_key_values,
                                    cache_position=cache_position, **kwargs)
                query, key, value = _graph_qkv
                if past_key_values is not None:
                    cos, sin = position_embeddings
                    key, value = past_key_values.update(key, value, module.layer_idx,
                        {"sin": sin, "cos": cos, "cache_position": cache_position})
                result, weights = upstream.eager_attention_forward(
                    module, query, key, value, attention_mask, dropout=0.0, scaling=module.scaling, **kwargs)
                return result.reshape(*hidden_states.shape[:-1], -1).contiguous(), weights
            return forward

        try:
            self.model._hif8_decode_graph = self
            for layer in layers:
                bind(layer, layer_wrapper)
                bind(layer.self_attn, attention_wrapper)
            yield self
        finally:
            for module, attr, original in reversed(saved):
                setattr(module, attr, original)
            del self.model._hif8_decode_graph
