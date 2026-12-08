"""Token/head QDQ used by the GLM decode graphs."""
from hif8_lab.quantization.formats import fake_quantize


def quantize_token_heads(x, format, scaling, std_multiplier, group_size=None):
    if format == "none":
        return x
    shape = x.shape
    rows = x.reshape(-1, shape[-1])
    if group_size:
        from hif8_lab.quantization.formats import quantize_rows_rule
        return quantize_rows_rule(
            rows, 1.0 if scaling == "std" else 0.0,
            std_multiplier if scaling == "std" else 1.0,
            1.0 if scaling == "std" else 0.0, format, group_size).reshape(shape)
    return fake_quantize(rows, format, "per_channel", axis=0,
                         asymmetric=scaling == "std", scaling=scaling,
                         std_multiplier=std_multiplier).reshape(shape)


class _QuantizedWriter:
    """Intercept only the new K/V passed to the upstream cache update."""
    def __init__(self, cache, policy, quantize, metadata, name, rotate_key=False):
        self.cache, self.quantize, self.metadata, self.name = cache, quantize, metadata, name
        self.rotate_key = rotate_key
        if cache is not None and getattr(cache, "_hif8_kv_policy", None) is not policy:
            if cache.get_seq_length() != 0:
                raise ValueError("KV8 requires an empty cache or a cache written by this quantization context")
            cache._hif8_kv_policy = policy

    def update(self, key, value, layer_idx, cache_kwargs=None):
        if self.rotate_key:
            key = hadamard(key)
        key, value = self.quantize(key), self.quantize(value)
        self.metadata["calls"][self.name] += 1
        self.metadata["new_tokens"][self.name] += key.shape[0] * key.shape[-2]
        if self.cache is None:
            self.metadata["uncached_calls"][self.name] += 1
            return key, value
        return self.cache.update(key, value, layer_idx, cache_kwargs)
