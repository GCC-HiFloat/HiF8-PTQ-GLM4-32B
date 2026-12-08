"""Batch independent WY output rows without changing the loss-reduction blocks."""
import torch

from hif8_lab.quantization import weight_search as ws


original_loss = ws._loss
ELEMENT_BUDGET = 32 * 1024 * 1024
_graphs = {}


def _reduce_eager(projected, residual, row_step):
    parts = []
    for offset in range(0, projected.shape[1], row_step):
        sub = slice(offset, offset + row_step)
        value = projected[:, sub].contiguous()
        if residual is not None:
            value = value + residual[:, sub, None]
        parts.append(value.square().mean(0))
    return torch.cat(parts)


def _reduce_graph(projected, residual, row_step):
    inputs = (projected,) if residual is None else (projected, residual)
    device = projected.device
    with torch.npu.device(device):
        current = torch.npu.current_stream(device)
        key = (str(device), current.npu_stream, row_step,
               tuple((tuple(x.shape), x.dtype) for x in inputs))
        if key not in _graphs:
            with torch.inference_mode(False), torch.no_grad():
                static = tuple(x.clone() for x in inputs)
                stream = torch.npu.Stream(device=device)
                stream.wait_stream(current)

                def run():
                    return _reduce_eager(static[0], static[1] if len(static) == 2 else None, row_step)

                with torch.npu.stream(stream):
                    for _ in range(2):
                        run()
                stream.synchronize()
                graph = torch.npu.NPUGraph()
                with torch.npu.graph(graph, stream=stream):
                    output = run()
                stream.synchronize()
            _graphs[key] = static, output, graph, stream
        static, output, graph, _ = _graphs[key]
        for destination, source in zip(static, inputs, strict=True):
            destination.copy_(source)
        graph.replay()
        return output.clone()


def batched_graph_loss(weight, scales, centers, x=None, residual_without=None):
    if x is None:
        return original_loss(weight, scales, centers, x, residual_without)
    parts = []
    elements = weight.shape[-1] * scales.shape[1]
    row_step = max(1, min(64, 2_000_000 // elements))
    step = max(row_step, (ELEMENT_BUDGET // elements // row_step) * row_step)
    for start in range(0, weight.shape[0], step):
        sl = slice(start, start + step)
        error = ws._quantize_units(weight[sl], scales[sl], centers[sl]) - weight[sl, None, :]
        projected = (x @ error.flatten(0, 1).T).reshape(x.shape[0], error.shape[0], error.shape[1])
        residual = None if residual_without is None else residual_without[:, sl]
        parts.append(_reduce_graph(projected, residual, row_step))
    return torch.cat(parts)
