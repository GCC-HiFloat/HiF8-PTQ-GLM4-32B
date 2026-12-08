"""Training-only inputs for WY and per-layer K/V selection."""
from contextlib import contextmanager
import hashlib
import math
import sys
from unittest.mock import patch

from datasets import load_dataset
import torch

from hif8_lab.quantization.formats import hif8_backend
from .fast_reference import fast_reference
from .kv_quantization import K0, quantize_heads
from .model import KV_LAYERS, sync
from .parameters import apply_weights


GRID = [K0] + [
    {"scaling": "std", "alpha": alpha, "center": center}
    for alpha in (0.5, 0.625, 1.0, math.sqrt(2), 2.0, 4.0)
    for center in ("zero", "mean") if (alpha, center) != (0.625, "mean")
] + [{"scaling": "amax", "center": "zero"}, {"scaling": "amax", "center": "zero", "amax_target": 8.0}]


def training_tokens(tokenizer, dataset_path, plan):
    if not dataset_path.is_dir():
        raise FileNotFoundError(dataset_path)
    dataset = load_dataset(str(dataset_path.resolve()), "wikitext-2-raw-v1", split="train")
    ids = tokenizer("\n\n".join(dataset["text"]), return_tensors="pt", add_special_tokens=False).input_ids
    if hashlib.sha256(ids.numpy().tobytes()).hexdigest() != plan["corpus_sha256"]:
        raise ValueError("WikiText-2 train/tokenizer differs from the reference calibration corpus")
    fit, transfer = (plan["starts"][side] for side in ("fit", "transfer"))
    assert len(set(fit + transfer)) == 128 and len(fit) == len(transfer) == 64
    assert all(0 <= start <= ids.shape[1] - 256 for start in fit + transfer)
    return ids


@contextmanager
def glm32_qdq(safe_prefill=False):
    from .graph_qdq import accelerated_qdq
    with fast_reference(), accelerated_qdq() as (_, reference, accelerated, select):
        def qdq(x, *args, **kwargs):
            if safe_prefill and x.shape[0] > 16:
                return reference(x, *args, **kwargs)
            return accelerated(x, *args, **kwargs)

        def exact(x, *args, **kwargs):
            value = qdq(x, *args, **kwargs)
            assert torch.equal(value, reference(x, *args, **kwargs)), ("GLM32 QDQ", tuple(x.shape))
            return value

        def verify(active):
            select(exact if active else qdq)

        verify(False)
        yield verify


def capture_wy(family, model, coverage, tokens, plan):
    """Capture the original first 32 input rows at each projection, under W1/A1/K0."""
    names = [item["module"] for item in coverage["linear_weights"]]
    device = model.get_input_embeddings().weight.device
    chunks, counts = {name: [] for name in names}, dict.fromkeys(names, 0)
    position = 0

    def keep(name, x):
        n = 32 - counts[name]
        if n > 0 and x.shape[0]:
            values = x[:n].detach().to("cpu", dtype=torch.bfloat16).clone()
            chunks[name].append(values)
            counts[name] += len(values)

    def observe(name):
        def hook(_module, args, kwargs):
            if counts[name] == 32:
                return
            x = args[0] if args else kwargs["input"]
            rows = x.reshape(-1, x.shape[-1])
            keep(name, rows[position:position+1])
        return hook

    handles = [model.get_submodule(name).register_forward_pre_hook(observe(name), with_kwargs=True, prepend=True)
               for name in names]
    try:
        with hif8_backend("reference"), torch.inference_mode():
            from .glm32.glm_kv import quantized_kv
            with fast_reference():
                apply_weights(model, family, coverage)
            with glm32_qdq() as verify, quantized_kv(model) as calls:
                # Two rows/window, in the same order as the original 128-row capture.
                for i, offset in enumerate(plan["starts"]["fit"][:16]):
                    ids = tokens[:, offset:offset+256].to(device)
                    verify(i == 0)
                    position = (offset // 256) % 255
                    prefix = model(input_ids=ids[:, :255], use_cache=True, logits_to_keep=1)
                    position = 0
                    output = model(input_ids=ids[:, 255:], past_key_values=prefix.past_key_values,
                                   use_cache=True, logits_to_keep=1)
                    assert output.past_key_values.get_seq_length() == 256
                    del prefix, output
                assert calls == [32] * len(KV_LAYERS[family])
    finally:
        for handle in handles:
            handle.remove()
    if min(counts.values()) != 32:
        raise ValueError(f"Incomplete WY routing coverage: {[(n, c) for n, c in counts.items() if c < 32]}")
    rows = {name: torch.cat(parts) for name, parts in chunks.items()}
    assert all(torch.isfinite(x).all() for x in rows.values())
    return rows


@contextmanager
def kc_path(family, recipe, model, coverage, directory, records, audit):
    from .glm32.glm_kv import quantized_kv

    with fast_reference():
        apply_weights(model, family, coverage, directory, records)
    with glm32_qdq(safe_prefill=recipe == "wy") as verify, quantized_kv(model, audit=audit):
        yield verify


def fit_kc(family, recipe, model, coverage, directory, records, tokens, plan):
    layers = KV_LAYERS[family]
    kv_attention = [model.model.layers[i].self_attn for i in layers]
    devices = [next(a.parameters()).device for a in kv_attention]
    device = model.get_input_embeddings().weight.device
    attention = sys.modules[type(kv_attention[0]).__module__]
    eager = attention.eager_attention_forward
    indexed = {layer: index for index, layer in enumerate(layers)}
    raw, state, results = {}, {}, {}

    def audit(layer, key, value, qk, qv, cached, *rest):
        raw[layer] = key, value
        assert cached is not None and (not rest or rest[0])
        if state["verify"]:
            assert torch.equal(cached[0][:, :, -key.shape[-2]:], qk)
            assert torch.equal(cached[1][:, :, -value.shape[-2]:], qv)

    def observe(module, query, key, value, mask, scaling, dropout=0.0, **kwargs):
        output = eager(module, query, key, value, mask, scaling, dropout, **kwargs)
        i = indexed[module.layer_idx]
        raw_k, raw_v = raw.pop(module.layer_idx)
        new = raw_k.shape[-2]
        old_k, old_v = key[:, :, :-new], value[:, :, :-new]
        indices = torch.linspace(0, query.shape[-2]-1, min(8, query.shape[-2]), device=query.device).long()
        sampled = query.index_select(-2, indices)
        mask_sample = mask.index_select(-2, indices) if mask is not None and mask.shape[-2] != 1 else mask

        def evaluate(k, v):
            return eager(module, sampled, k, v, mask_sample, scaling, dropout, **kwargs)[0].float()

        ref_k, ref_v = torch.cat((old_k, raw_k), -2), torch.cat((old_v, raw_v), -2)
        target = evaluate(ref_k, ref_v)
        energy = target.square().mean().clamp_min(1e-20)

        def error(out):
            return (out-target).square().mean()/energy

        if state["side"] == "fit":
            k, v = [], []
            for rule in GRID:
                new_k = torch.cat((old_k, quantize_heads(raw_k, rule)), -2)
                new_v = torch.cat((old_v, quantize_heads(raw_v, rule)), -2)
                k.append(error(evaluate(new_k, ref_v)))
                v.append(error(evaluate(ref_k, new_v)))
            state["errors"][i][0] += torch.stack(k)
            state["errors"][i][1] += torch.stack(v)
        else:
            k, v = state["chosen"][i]
            new_k = torch.cat((old_k, quantize_heads(raw_k, GRID[k])), -2)
            new_v = torch.cat((old_v, quantize_heads(raw_v, GRID[v])), -2)
            state["errors"][i][0] += error(evaluate(key, value))
            state["errors"][i][1] += error(evaluate(new_k, new_v))
        state["seen"][i] += 1
        return output

    def stored(cache):
        return [(layer.keys, layer.values) for layer in cache.layers]

    with torch.inference_mode(), hif8_backend("reference"), patch.object(attention, "eager_attention_forward", observe), \
            kc_path(family, recipe, model, coverage, directory, records, audit) as verify:
        for side in ("fit", "transfer"):
            chunks = []
            state["side"] = side
            windows = plan["starts"][side]
            for start in range(0, len(windows), 8):
                block = windows[start:start+8]
                state["seen"] = [0] * len(layers)
                shape = (2, len(GRID)) if side == "fit" else (2,)
                state["errors"] = [torch.zeros(shape, device=d, dtype=torch.float32) for d in devices]
                for index, offset in enumerate(block, start):
                    state["verify"] = side == "transfer" and index == 0
                    verify(state["verify"])
                    ids = tokens[:, offset:offset+256].to(device)
                    prefix = model(input_ids=ids[:, :255], use_cache=True, logits_to_keep=1)
                    if state["verify"]:
                        old = [(k.clone(), v.clone()) for k, v in stored(prefix.past_key_values)]
                    output = model(input_ids=ids[:, 255:], past_key_values=prefix.past_key_values,
                                   use_cache=True, logits_to_keep=1)
                    assert output.past_key_values.get_seq_length() == 256
                    if state["verify"]:
                        for (k, v), (old_k, old_v) in zip(stored(output.past_key_values), old, strict=True):
                            assert torch.equal(k[:, :, :-1], old_k) and torch.equal(v[:, :, :-1], old_v)
                        del old
                    del prefix, output
                assert not raw and state["seen"] == [2 * len(block)] * len(layers)
                data = torch.stack([x.cpu() for x in state["errors"]])
                assert torch.isfinite(data).all()
                chunks.append(data)
                print("KC", side, start+len(block), f"/{len(windows)}", flush=True)
            reduced = torch.stack(chunks).sum(0)
            results[side] = reduced
            if side == "fit":
                state["chosen"] = reduced.argmin(-1).tolist()
        sync()
    rules = {str(layer): {kind: GRID[j] for kind, j in zip(("k", "v"), choices, strict=True)}
             for layer, choices in zip(layers, state["chosen"], strict=True)}
    return rules, results
