"""Offline HIF8 scale/center selection, scored after BF16 reconstruction."""
from dataclasses import dataclass, replace
import hashlib

import torch

from .formats import _last_group_stats, round_format

MAX_VALUE = 32768.0


@dataclass(frozen=True)
class SearchSpec:
    objective: str = "weight_mse"
    asymmetric: bool = False
    group_size: int | None = None
    rows: int = 32
    shortlist: int = 3
    sweeps: int = 2

    def __post_init__(self):
        if self.objective not in {"weight_mse", "output_mse"}:
            raise ValueError(f"Unknown weight objective: {self.objective}")
        if self.group_size is not None and self.group_size < 1:
            raise ValueError("Group size must be positive")
        if min(self.rows, self.shortlist, self.sweeps) < 1:
            raise ValueError("Search budget fields must be positive")


def tensor_digest(tensor):
    tensor = tensor.detach().cpu().contiguous()
    digest = hashlib.sha256(str((tensor.dtype, tuple(tensor.shape))).encode())
    digest.update(tensor.view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def _quantize_units(weight, scales, centers, group_size=None):
    """[U,I] and [U,K] parameters -> [U,K,I] BF16-stored reconstructions in FP32."""
    width = group_size or weight.shape[-1]
    weight = weight.reshape(-1, 1, width)
    source = weight.expand(-1, scales.shape[1], -1)
    if weight.device.type == "npu":
        from .hif8_kernels import row_qdq
        result = row_qdq(source.reshape(-1, width).contiguous(), scales.reshape(-1, 1).contiguous(),
                         centers.reshape(-1, 1).contiguous())
        return result.to(torch.bfloat16).float().reshape(source.shape)
    q = round_format((source - centers[..., None]) / scales[..., None], "hif8")
    return (q * scales[..., None] + centers[..., None]).to(torch.bfloat16).float()


def _loss(weight, scales, centers, x=None, residual_without=None):
    """Per output row/candidate loss; group updates include the rest-of-row residual."""
    parts = []
    elements = weight.shape[-1] * scales.shape[1]
    step = (max(1, 32 * 1024 * 1024 // elements) if x is None
            else max(1, min(64, 2_000_000 // elements)))
    for start in range(0, weight.shape[0], step):
        sl = slice(start, start + step)
        error = _quantize_units(weight[sl], scales[sl], centers[sl]) - weight[sl, None, :]
        if x is None:
            parts.append(error.square().mean(-1))
        else:
            projected = (x @ error.flatten(0, 1).T).reshape(x.shape[0], error.shape[0], error.shape[1])
            if residual_without is not None:
                projected = projected + residual_without[:, sl, None]
            parts.append(projected.square().mean(0))
    return torch.cat(parts)


def _choose(scales, centers, losses):
    index = losses.argmin(1, keepdim=True)
    return scales.gather(1, index), centers.gather(1, index), losses.gather(1, index)


def _search_units(weight, spec, x=None, residual_without=None, incumbent=None):
    """Quarter-octave grid; three distinct basins per center; scale/center refinement."""
    stats = _last_group_stats(weight, weight.shape[1], need_range=True)
    delta = torch.where(stats["amax"] > 0, stats["amax"] / MAX_VALUE, torch.ones_like(stats["amax"]))
    sigma = stats["variance"].sqrt()
    offsets = torch.arange(-32, 65, device=weight.device, dtype=torch.float32) / 4
    modes = [(torch.zeros_like(delta), False)]
    if spec.asymmetric:
        modes += [(torch.zeros_like(delta), True), (stats["mean"], True),
                  ((stats["minimum"] + stats["maximum"]) / 2, True)]
    candidates, centers, losses = [], [], []
    evaluated, extended = 0, False

    def score(scale, center):
        nonlocal evaluated
        evaluated += scale.shape[1]
        return _loss(weight, scale, center, x, residual_without)

    for initial_center, free_center in modes:
        std_scale = torch.where(sigma > 0, sigma, delta)
        scales = torch.cat((delta * offsets.exp2()[None, :], std_scale, 2 * std_scale), dim=1)
        cs = initial_center.expand_as(scales)
        errors = score(scales, cs)
        # Extend only when a best coarse candidate actually hits an endpoint.
        pick = errors.argmin(1)
        low, high = bool((pick == 0).any()), bool((pick == offsets.numel() - 1).any())
        if low or high:
            extended = True
            extra = []
            if low:
                extra.append(torch.arange(-48, -32, device=weight.device).float() / 4)
            if high:
                extra.append(torch.arange(65, 81, device=weight.device).float() / 4)
            extra = torch.cat(extra)
            extra_scale = delta * extra.exp2()[None, :]
            extra_center = initial_center.expand_as(extra_scale)
            scales = torch.cat((scales, extra_scale), 1)
            cs = torch.cat((cs, extra_center), 1)
            errors = torch.cat((errors, score(extra_scale, extra_center)), 1)
        best_s, best_c, best_l = _choose(scales, cs, errors)
        candidates.append(best_s); centers.append(best_c); losses.append(best_l)
        ranked = errors.clone()
        for _ in range(spec.shortlist):
            s, c, _ = _choose(scales, cs, ranked)
            ranked = ranked.masked_fill((torch.log2(scales / s)).abs() <= 0.5, float("inf"))
            for scale_step, center_step in ((1 / 16, 1 / 8), (1 / 256, 1 / 64)):
                direction = torch.arange(-2, 3, device=weight.device).float()[None, :]
                ss = s * (direction * scale_step).exp2()
                cc = c.expand_as(ss)
                s, c, _ = _choose(ss, cc, score(ss, cc))
                if free_center:
                    cc = c + sigma * direction * center_step
                    ss = s.expand_as(cc)
                    s, c, _ = _choose(ss, cc, score(ss, cc))
            candidates.append(s); centers.append(c); losses.append(score(s, c))
    if incumbent is not None:
        s, c = incumbent
        candidates.append(s); centers.append(c); losses.append(score(s, c))
    scale, center, loss = _choose(torch.cat(candidates, 1), torch.cat(centers, 1), torch.cat(losses, 1))
    return scale, center, loss, evaluated, extended


@torch.no_grad()
def search_module(weight, x, spec: SearchSpec):
    x = x[:spec.rows].to(weight.device).float()
    if x.shape[0] == 0:
        raise ValueError("Weight search needs real calibration rows")
    w = weight.float()
    group = spec.group_size or w.shape[1]
    if w.shape[1] % group:
        raise ValueError("Weight search requires complete feature groups")
    outputs, width = w.shape
    units = w.reshape(-1, group)
    stats = _last_group_stats(w, group, need_range=False)
    amax_scale = torch.where(stats["amax"] > 0, stats["amax"] / MAX_VALUE, torch.ones_like(stats["amax"]))
    amax_center = torch.zeros_like(amax_scale)

    def reconstruct(s, c):
        return _quantize_units(units, s.reshape(-1, 1), c.reshape(-1, 1)).reshape(w.shape)

    amax_y = (x @ (reconstruct(amax_scale, amax_center) - w).T).square().mean(0)
    if spec.group_size is None:
        scale, center, _, evaluated, extended = _search_units(w, spec, x if spec.objective == "output_mse" else None)
        trace = []
    else:
        scale, center, _, evaluated, extended = _search_units(units, spec)
        scale, center = scale.reshape(outputs, -1), center.reshape(outputs, -1)
        trace = []
        if spec.objective == "output_mse":
            solutions = []
            for label, start_s, start_c in (("lw", scale, center), ("amax", amax_scale, amax_center)):
                s, c = start_s.clone(), start_c.clone()
                wq = reconstruct(s, c)
                residual = x @ (wq - w).T
                for sweep in range(spec.sweeps):
                    before = residual.square().mean(0)
                    for g in range(width // group):
                        cols = slice(g * group, (g + 1) * group)
                        xg, wg = x[:, cols], w[:, cols]
                        other = residual - xg @ (wq[:, cols] - wg).T
                        gs, gc, _, count, expanded = _search_units(
                            wg, spec, xg, other, incumbent=(s[:, g:g+1], c[:, g:g+1]))
                        candidate = _quantize_units(wg, gs, gc).squeeze(1)
                        candidate_residual = other + xg @ (candidate - wg).T
                        improve = candidate_residual.square().mean(0) < residual.square().mean(0)
                        s[:, g:g+1] = torch.where(improve[:, None], gs, s[:, g:g+1])
                        c[:, g:g+1] = torch.where(improve[:, None], gc, c[:, g:g+1])
                        wq[:, cols] = torch.where(improve[:, None], candidate, wq[:, cols])
                        residual = torch.where(improve[None, :], candidate_residual, residual)
                        evaluated += count
                        extended = extended or expanded
                    # Recompute the full residual instead of accumulating update roundoff.
                    residual = x @ (wq - w).T
                    trace.append({"start": label, "sweep": sweep, "before": float(before.mean()),
                                  "after": float(residual.square().mean())})
                solutions.append((s, c, residual.square().mean(0)))
            use_first = solutions[0][2] <= solutions[1][2]
            scale = torch.where(use_first[:, None], solutions[0][0], solutions[1][0])
            center = torch.where(use_first[:, None], solutions[0][1], solutions[1][1])
            # Compare complete output rows against every fixed reference recipe.
            sigma = stats["variance"].sqrt()
            sigma_scale = torch.where(sigma > 0, sigma, amax_scale)
            sigma2_scale = torch.where(sigma > 0, 2 * sigma, amax_scale)
            amax8_scale = torch.where(stats["amax"] > 0, stats["amax"] / 8, torch.ones_like(stats["amax"]))
            loss = (x @ (reconstruct(scale, center) - w).T).square().mean(0)
            for anchor in (amax_scale, amax8_scale, sigma_scale, sigma2_scale):
                anchor_loss = (x @ (reconstruct(anchor, amax_center) - w).T).square().mean(0)
                keep = anchor_loss < loss
                scale = torch.where(keep[:, None], anchor, scale)
                center = torch.where(keep[:, None], amax_center, center)
                loss = torch.where(keep, anchor_loss, loss)
            if spec.asymmetric:
                symmetric = search_module(weight, x, replace(spec, asymmetric=False))
                current = (x @ (reconstruct(scale, center) - w).T).square().mean(0)
                keep = current <= symmetric["loss_output"]
                scale = torch.where(keep[:, None], scale, symmetric["scale"])
                center = torch.where(keep[:, None], center, symmetric["center"])
                evaluated += symmetric["candidates"]
    wq = reconstruct(scale, center)
    return {"scale": scale, "center": center,
            "loss_weight": (wq - w).square().reshape(outputs, -1, group).mean(-1),
            "loss_output": (x @ (wq - w).T).square().mean(0), "amax_loss_output": amax_y,
            "candidates": evaluated, "shortlist": spec.shortlist,
            "boundary_extended": extended, "rows": x.shape[0], "coordinate_trace": trace}


def apply_params(weight, scale, center, group_size=None):
    group = group_size or weight.shape[-1]
    units = weight.reshape(-1, group)
    scale, center = scale.reshape(-1, 1).to(units.device), center.reshape(-1, 1).to(units.device)
    step = max(1, 2_000_000 // group)
    with torch.no_grad():
        for start in range(0, units.shape[0], step):
            sl = slice(start, start + step)
            units[sl].copy_(_quantize_units(units[sl], scale[sl], center[sl]).squeeze(1).to(units.dtype))
