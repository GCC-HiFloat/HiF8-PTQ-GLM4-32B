from pathlib import Path

import torch
import torch_npu  # Registers the NPU backend before Transformers/Accelerate load.
from transformers import AutoModelForCausalLM, AutoTokenizer


def load_model(config: dict):
    path = Path(config["path"])
    if not (path / "config.json").is_file():
        raise FileNotFoundError(path / "config.json")
    if not torch.npu.is_available():
        raise RuntimeError("NPU unavailable in the active environment")
    device = config.get("device", "npu:0")
    if not device.startswith("npu:"):
        raise ValueError("This project requires an explicit NPU device")
    torch.npu.set_device(device)
    dtype = config.get("dtype", "bfloat16")
    if dtype not in {"bfloat16", "float16", "float32"}:
        raise ValueError(f"Unsupported computation dtype: {dtype}")
    kwargs = dict(local_files_only=True, trust_remote_code=config.get("trust_remote_code", False))
    tokenizer = AutoTokenizer.from_pretrained(str(path), **kwargs)
    placement = config.get("device_map", "single")
    load_kwargs = {}
    if placement == "single":
        load_kwargs["device_map"] = {"": device}
    elif placement in {"auto", "balanced"}:
        load_kwargs["device_map"] = placement
        load_kwargs["max_memory"] = {int(k) if k.isdigit() else k: v for k, v in config["max_memory"].items()}
    else:
        raise ValueError(f"Unsupported device placement: {placement}")
    model = AutoModelForCausalLM.from_pretrained(
        str(path), torch_dtype=getattr(torch, dtype),
        attn_implementation=config.get("attention", "eager"),
        **kwargs, **load_kwargs,
    ).eval()
    if any(p.device.type != "npu" for p in model.parameters()):
        raise RuntimeError("Model is not fully resident on NPUs; increase configured NPU memory/devices")
    model.requires_grad_(False)
    return model, tokenizer
