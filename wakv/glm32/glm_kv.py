"""Quantize new GLM32 K/V values exactly once before writing the real cache."""
from contextlib import contextmanager
from types import MethodType

from ..kv_quantization import K0, quantize_heads


@contextmanager
def quantized_kv(model, rules=None, audit=None):
    layers = [layer.self_attn for layer in model.model.layers]
    if len(layers) != 61 or model.config.num_key_value_heads != 2 or any(layer.head_dim != 128 for layer in layers):
        raise ValueError("Expected 61 GLM32 layers and two 128-dimensional KV heads")
    rules = rules or {i: {"k": K0, "v": K0} for i in range(len(layers))}
    if set(rules) != set(range(61)) or any(set(pair) != {"k", "v"} for pair in rules.values()):
        raise ValueError("Expected separate K/V rules for all 61 layers")
    originals = {layer: layer.forward for layer in layers}
    calls = [0] * len(layers)
    policy = object()

    class Writer:
        def __init__(self, cache):
            if cache is None:
                raise ValueError("A real KV cache is required")
            self.cache = cache
            if getattr(cache, "_glm32_kv_policy", None) is not policy:
                if cache.get_seq_length() != 0:
                    raise ValueError("Expected a new KV cache")
                cache._glm32_kv_policy = policy

        def update(self, key, value, layer_idx, cache_kwargs=None):
            calls[layer_idx] += 1
            pair = rules[layer_idx]
            quantized_key = quantize_heads(key, pair["k"])
            quantized_value = quantize_heads(value, pair["v"])
            result = self.cache.update(quantized_key, quantized_value, layer_idx, cache_kwargs)
            if audit is not None:
                audit(layer_idx, key, value, quantized_key, quantized_value, result)
            return result

    def forward(module, hidden_states, position_embeddings=None, attention_mask=None,
                past_key_values=None, cache_position=None, **kwargs):
        return originals[module](hidden_states, position_embeddings=position_embeddings, attention_mask=attention_mask,
                                 past_key_values=Writer(past_key_values), cache_position=cache_position, **kwargs)

    try:
        for layer in layers:
            layer.forward = MethodType(forward, layer)
        yield calls
    finally:
        for layer, original in originals.items():
            layer.forward = original
