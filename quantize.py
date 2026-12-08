"""Run offline W search and KC calibration, then save the inference parameters."""
import argparse
import gc
import os
from pathlib import Path
import time
from unittest.mock import patch

os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TASK_QUEUE_ENABLE", "1")

import torch
import torch_npu  # Register NPU.

from hif8_lab.quantization import weight_search as ws
from wakv.calibration import capture_wy, fit_kc, training_tokens
from wakv.model import CONFIGS, MODELS, WIKITEXT, prepare_model, read, read_weight, sync, weight_catalog, write
from wakv.parameters import digest, scale_path


def search_weights(family, recipe, model_path, output, inputs, original_wy):
    catalog = weight_catalog(family, model_path)
    spec = ws.SearchSpec(objective="weight_mse" if recipe == "wl" else "output_mse", group_size=128)
    records = {}
    (output / "scales").mkdir()
    if recipe == "wy":
        from wakv.wy_batched import batched_graph_loss
        loss = batched_graph_loss
    else:
        loss = ws._loss
    torch.npu.set_device(0)
    with torch.no_grad():
        for i, (name, sources) in enumerate(catalog.items(), 1):
            weight = read_weight(model_path, sources)
            source = ws.tensor_digest(weight)
            on_device = weight.to("npu:0")
            if recipe == "wl":
                scale, center, _, _, _ = ws._search_units(on_device.float().reshape(-1, 128), spec)
                scale = scale.reshape(weight.shape[0], -1)
            else:
                with patch.object(ws, "_loss", ws._loss if name in original_wy else loss):
                    result = ws.search_module(on_device, inputs.pop(name), spec)
                assert result["rows"] == 32
                scale, center = result["scale"], result["center"]
                del result
            if not bool(torch.isfinite(scale).all() and (scale > 0).all() and (center == 0).all()):
                raise ValueError(f"Invalid scale or center: {name}")
            scale = scale.cpu()
            torch.save(scale, scale_path(output, name))
            records[name] = [source, ws.tensor_digest(scale)]
            if i % 128 == 0 or i == len(catalog):
                print(f"WEIGHT_SEARCH {family} {recipe} {i}/{len(catalog)}", flush=True)
            del weight, on_device, scale, center
    if recipe == "wy":
        from wakv.wy_batched import _graphs
        _graphs.clear()
    return records


def release_memory():
    sync()
    gc.collect()
    for device in range(torch.npu.device_count()):
        with torch.npu.device(device):
            torch.npu.empty_cache()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("glm32",), default="glm32")
    parser.add_argument("--recipe", choices=("wl", "wy"), required=True)
    parser.add_argument("--model-path", type=Path)
    parser.add_argument("--calibration-data", type=Path, default=WIKITEXT, help="Local WikiText-2 dataset directory")
    parser.add_argument("--output", type=Path, required=True, help="New directory for the PTQ parameters")
    args = parser.parse_args()
    family, recipe = args.model, args.recipe
    args.model_path = args.model_path or Path("models") / MODELS[family]
    if torch.npu.device_count() != 2:
        parser.error("Select 2 devices with ASCEND_RT_VISIBLE_DEVICES")
    if not (args.model_path / "model.safetensors.index.json").is_file() or not args.calibration_data.is_dir():
        parser.error("Provide the local safetensors checkpoint and WikiText-2 directory")
    args.output.mkdir(parents=True)
    start = time.monotonic()
    torch.manual_seed(42)
    torch.npu.manual_seed_all(42)
    plan = read(CONFIGS / "calibration.json")[family]
    expected = read(CONFIGS / "reference.json")[family][recipe]
    inputs = None
    if recipe == "wy":
        model, tokenizer, coverage = prepare_model(family, args.model_path)
        tokens = training_tokens(tokenizer, args.calibration_data, plan)
        inputs = capture_wy(family, model, coverage, tokens, plan)
        del model, tokenizer, coverage
        release_memory()
        if digest({name: ws.tensor_digest(x) for name, x in inputs.items()}) != plan["wy_inputs_sha256"]:
            raise ValueError("Captured WY input rows differ from the historical calibration rows")
    records = search_weights(family, recipe, args.model_path, args.output, inputs, set(plan.get("wy_original_loss", ())))
    release_memory()
    model, tokenizer, coverage = prepare_model(family, args.model_path)
    if recipe == "wl":
        tokens = training_tokens(tokenizer, args.calibration_data, plan)
    rules, errors = fit_kc(family, recipe, model, coverage, args.output, records, tokens, plan)
    comparisons = {"weight_scales_match": digest(records) == expected["weights_sha256"],
                   "kc_rules_match": rules == expected["kc"]}
    write(args.output / "parameters.json", {"version": "hif8-fp-center-v1", "model": family, "recipe": recipe,
                                            "weights": records, "kc": rules, "reference": comparisons,
                                            "kc_transfer_joint_nmse": (errors["transfer"] / 128).tolist(),
                                            "ptq_seconds": time.monotonic()-start})
    print("PTQ_COMPLETED", args.output / "parameters.json", comparisons, flush=True)
    if not all(comparisons.values()):
        raise SystemExit("PTQ parameters differ from the historical reference")


if __name__ == "__main__":
    main()
