"""Inspect the supported Linear weights and explicit floating-point exemptions."""
from torch import nn


def inspect_coverage(model: nn.Module) -> dict:
    selected, skipped, unsupported = [], [], []
    head = model.get_output_embeddings() if hasattr(model, "get_output_embeddings") else None
    for name, module in model.named_modules():
        parameters = list(module.named_parameters(recurse=False))
        if not parameters:
            continue
        router = any(part in {"gate", "router"} for part in name.split("."))
        for key, parameter in parameters:
            item = {"name": f"{name}.{key}".lstrip("."), "shape": list(parameter.shape), "numel": parameter.numel(), "module_type": type(module).__name__}
            if module is head or isinstance(module, nn.Embedding) or router or parameter.ndim < 2:
                item["reason"] = "output_head" if module is head else "embedding" if isinstance(module, nn.Embedding) else "router" if router else "bias_or_norm_or_vector"
                skipped.append(item)
            elif type(module) is nn.Linear and key == "weight":
                item["module"] = name
                selected.append(item)
            else:
                item["reason"] = "nonstandard_matrix_or_fused_expert"
                unsupported.append(item)
    total = sum(p.numel() for p in model.parameters())
    return {"linear_weights": selected, "skipped": skipped, "unsupported": unsupported,
            "expert_adapters": getattr(model, "_hif8_expert_adapters", []),
            "total_parameters": total, "selected_weight_parameters": sum(v["numel"] for v in selected)}
