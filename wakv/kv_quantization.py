"""HiF8 QDQ for each token and KV head."""
from hif8_lab.quantization.formats import quantize_rows_rule


K0 = {"scaling": "std", "alpha": 0.625, "center": "mean"}


def quantize_heads(x, rule):
    shape = x.shape
    rows = x.reshape(-1, shape[-1])
    return quantize_rows_rule(
        rows,
        1.0 if rule["scaling"] == "std" else 0.0,
        rule.get("alpha", 1.0),
        1.0 if rule["center"] == "mean" else 0.0,
        "hif8",
        group_size=shape[-1],
        amax_target=rule.get("amax_target"),
    ).reshape(shape)
