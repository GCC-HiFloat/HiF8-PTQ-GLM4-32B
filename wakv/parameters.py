"""Apply completed PTQ parameters. No training rows or search are needed here."""
from dataclasses import asdict
import hashlib
import json

import torch

from hif8_lab.quantization import formats
from hif8_lab.quantization.weight_search import apply_params, tensor_digest
from .model import KV_LAYERS, LINEARS, read


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def scale_path(directory, name):
    return directory / "scales" / (name.replace(".", "__") + ".pt")


def load_parameters(directory, family, recipe):
    result = read(directory / "parameters.json")
    if (result["model"], result["recipe"], result["version"]) != (family, recipe, "hif8-fp-center-v1"):
        raise ValueError("PTQ directory belongs to a different model or recipe")
    assert set(map(int, result["kc"])) == set(KV_LAYERS[family])
    assert len(result["weights"]) == LINEARS[family]
    return result


def activation_input(_module, args, kwargs):
    def qdq(x):
        return formats.fake_quantize(x, "hif8", "per_group", axis=-1, scaling="std", std_multiplier=1.0,
                                      group_size=128)
    if args:
        return (qdq(args[0]), *args[1:]), kwargs
    return args, kwargs | {"input": qdq(kwargs["input"])}


@torch.no_grad()
def apply_weights(model, family, coverage, directory=None, records=None):
    # No directory means W1, used only to collect the WY training inputs.
    names = [item["module"] for item in coverage["linear_weights"]]
    if records is not None and set(names) != set(records):
        raise ValueError("Stored scales do not cover the checkpoint's Linear modules")
    conf = formats.QuantizationConfig(format="hif8", weight_granularity="per_group", weight_group_size=128,
                                      activation_granularity="per_group", activation_group_size=128,
                                      activation_scaling="std", activation_std_multiplier=1.0, attention_scaling="none")
    for i, name in enumerate(names, 1):
        module = model.get_submodule(name)
        weight = module.weight
        if directory is None:
            for start in range(0, weight.shape[0], 256):
                chunk = weight[start:start + 256]
                chunk.copy_(formats.fake_quantize(chunk, "hif8", "per_group", axis=-1, scaling="std",
                                                   std_multiplier=1.0, group_size=128))
        else:
            scale = torch.load(scale_path(directory, name), map_location="cpu", weights_only=True)
            source_hash, scale_hash = records[name]
            if (tensor_digest(weight) != source_hash or tensor_digest(scale) != scale_hash
                    or tuple(scale.shape) != (weight.shape[0], weight.shape[1] // 128)
                    or not bool(torch.isfinite(scale).all() and (scale > 0).all())):
                raise ValueError(f"Checkpoint or scale mismatch: {name}")
            scale = scale.to(weight.device)
            apply_params(weight, scale, torch.zeros_like(scale), 128)
        module._hif8_config = conf
        module.register_forward_pre_hook(activation_input, with_kwargs=True)
        if i % 128 == 0 or i == len(names):
            print(f"WEIGHTS_APPLIED {i}/{len(names)}", flush=True)
    coverage["quantization"] = asdict(conf)
    coverage["quantized_modules"] = names
