"""Model placement and logical projection coverage for GLM-4-32B."""
import json
from pathlib import Path

import torch
import torch_npu  # Register the NPU device backend.
from safetensors import safe_open

from hif8_lab.models.loading import load_model
from hif8_lab.quantization.linear import inspect_coverage


CONFIGS = Path(__file__).resolve().parents[1] / "configs"
KV_LAYERS = {"glm32": tuple(range(61))}
LINEARS = {"glm32": 366}
MODELS = {"glm32": "zai-org/GLM-4-32B-0414"}
WIKITEXT = Path("datasets/Salesforce__wikitext")


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    temp = path.with_suffix(path.suffix + ".partial")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str) + "\n")
    temp.replace(path)


def sync():
    for device in range(torch.npu.device_count()):
        torch.npu.synchronize(device)


def memory():
    return {str(d): {"allocated": torch.npu.memory_allocated(d), "reserved": torch.npu.memory_reserved(d),
                     "peak_allocated": torch.npu.max_memory_allocated(d)} for d in range(torch.npu.device_count())}


def prepare_model(family, path):
    expected_linears = LINEARS[family]
    cards = 2
    if torch.npu.device_count() != cards:
        raise RuntimeError(f"Expose exactly {cards} reserved NPUs for {family} with ASCEND_RT_VISIBLE_DEVICES")
    config = dict(path=str(path.resolve()), dtype="bfloat16", device="npu:0",
                  device_map="balanced", attention="eager",
                  max_memory={str(i): "52GiB" for i in range(cards)})
    model, tokenizer = load_model(config)
    coverage = inspect_coverage(model)
    if len(coverage["linear_weights"]) != expected_linears or coverage["unsupported"]:
        raise ValueError(f"Unexpected Linear coverage for {family}: {len(coverage['linear_weights'])}")
    return model, tokenizer, coverage


def weight_catalog(family, path):
    mapping = read(path / "model.safetensors.index.json")["weight_map"]
    result = {}
    for key, shard in sorted(mapping.items()):
        if not key.startswith("model.layers.") or not key.endswith(".weight"):
            continue
        name = key.removesuffix(".weight")
        if name.rsplit(".", 1)[-1] not in ("q_proj", "k_proj", "v_proj", "o_proj", "gate_up_proj", "down_proj"):
            continue
        result[name] = [(key, shard)]
    assert len(result) == LINEARS[family], (family, len(result))
    return result


def read_weight(path, sources):
    parts = []
    for name, shard in sources:
        with safe_open(path / shard, framework="pt", device="cpu") as handle:
            parts.append(handle.get_tensor(name))
    return parts[0] if len(parts) == 1 else torch.cat(parts, dim=0)
