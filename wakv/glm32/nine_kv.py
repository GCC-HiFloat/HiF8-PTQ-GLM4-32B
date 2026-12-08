"""GLM32 K/V QDQ for both uncached likelihood and cached generation."""
from contextlib import contextmanager
from types import MethodType

from ..kv_quantization import quantize_heads


@contextmanager
def quantized_kv(model, rules, quantizer=None, audit=None):
    layers = [layer.self_attn for layer in model.model.layers]
    assert len(layers) == 61 and set(rules) == set(range(61))
    assert all(layer.head_dim == 128 for layer in layers)
    assert model.config.num_key_value_heads == 2
    report = {"proxy_calls": [0] * 61, "cached_calls": [0] * 61,
              "new_tokens": [0] * 61, "q_quantized": False, "p_quantized": False}
    originals = {layer: layer.forward for layer in layers}
    policy = object()

    class Writer:
        def __init__(self, cache):
            self.cache = cache
            if cache is not None and getattr(cache, "_nine_kv_policy", None) is not policy:
                if cache.get_seq_length() != 0:
                    raise ValueError("K/V QDQ requires a fresh cache under the selected rules")
                cache._nine_kv_policy = policy

        def update(self, key, value, layer_idx, cache_kwargs=None):
            rule = rules[layer_idx]
            if quantizer is None:
                qk, qv = quantize_heads(key, rule["k"]), quantize_heads(value, rule["v"])
            else:
                qk = quantizer(key, rule["k"], layer_idx, "k")
                qv = quantizer(value, rule["v"], layer_idx, "v")
            report["proxy_calls" if self.cache is None else "cached_calls"][layer_idx] += 1
            report["new_tokens"][layer_idx] += key.shape[0] * key.shape[-2]
            result = (qk, qv) if self.cache is None else self.cache.update(qk, qv, layer_idx, cache_kwargs)
            if audit is not None:
                audit(layer_idx, key, value, qk, qv, result, self.cache is not None)
            return result

    def forward(module, hidden_states, position_embeddings=None, attention_mask=None,
                past_key_values=None, cache_position=None, **kwargs):
        return originals[module](hidden_states, position_embeddings=position_embeddings,
                                 attention_mask=attention_mask, past_key_values=Writer(past_key_values),
                                 cache_position=cache_position, **kwargs)

    try:
        for layer in layers:
            layer.forward = MethodType(forward, layer)
        yield report
    finally:
        for layer, original in originals.items():
            layer.forward = original
