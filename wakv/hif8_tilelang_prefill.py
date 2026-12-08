"""Fixed-parameter HIF8 QDQ for contiguous complete group128 inputs."""
from functools import lru_cache

import torch
import tilelang
import tilelang.language as T


PASSES = {
    tilelang.PassConfigKey.TL_ASCEND_AUTO_CV_COMBINE: True,
    tilelang.PassConfigKey.TL_ASCEND_AUTO_SYNC: True,
    tilelang.PassConfigKey.TL_ASCEND_MEMORY_PLANNING: True,
    tilelang.PassConfigKey.TL_ASCEND_AUTO_CV_SYNC: True,
}


@tilelang.jit(out_idx=[-1], pass_configs=PASSES)
def packed(G, BG):
    K = 128

    @T.prim_func
    def main(A: T.Tensor((G, K), "bfloat16"),
             S: T.Tensor((G,), "float32"),
             C: T.Tensor((G,), "float32"),
             D: T.Tensor((G, K), "bfloat16")):
        with T.Kernel(T.ceildiv(G, BG), threads=1, is_npu=True) as pid:
            x16 = T.alloc_shared((BG, K), "bfloat16")
            x = T.alloc_shared((BG, K), "float32")
            scale = T.alloc_shared((BG,), "float32")
            center = T.alloc_shared((BG,), "float32")
            st = T.alloc_shared((BG, K), "float32")
            ct = T.alloc_shared((BG, K), "float32")
            z = T.alloc_shared((BG, K), "float32")
            mag = T.alloc_shared((BG, K), "float32")
            bits = T.alloc_shared((BG, K), "int32")
            step_bits = T.alloc_shared((BG, K), "int32")
            sign_bits = T.alloc_shared((BG, K), "int32")
            exponent = T.alloc_shared((BG, K), "int32")
            scratch = T.alloc_shared((BG, K), "int32")
            absolute_exponent = T.alloc_shared((BG, K), "int32")
            mantissa = T.alloc_shared((BG, K), "int32")
            power = T.alloc_shared((BG, K), "int32")
            step = T.alloc_shared((BG, K), "float32")
            inverse = T.alloc_shared((BG, K), "float32")
            qi = T.alloc_shared((BG, K), "int32")
            rounded = T.alloc_shared((BG, K), "float32")

            T.copy(A[pid * BG, 0], x16)
            T.copy(S[pid * BG], scale)
            T.copy(C[pid * BG], center)
            T.tile.cast(x, x16, "CAST_NONE", BG * K)
            T.tile.broadcast(st, scale, axis=1)
            T.tile.broadcast(ct, center, axis=1)
            T.tile.sub(x, x, ct)
            T.tile.div(x, x, st)
            T.tile.clamp(z, x, -32768.0, 32768.0, BG * K)
            T.tile.abs(mag, z)
            T.reinterpretcast(bits, mag, "int32_t")
            T.tile.bitwise_rshift(exponent, bits, 23)
            T.tile.sub(exponent, exponent, 127)
            T.tile.mul(scratch, exponent, -1)
            T.tile.max(absolute_exponent, exponent, scratch)
            T.tile.sub(scratch, absolute_exponent, 3)
            T.tile.max(scratch, scratch, 0)
            T.tile.min(scratch, scratch, 1)
            T.tile.sub(mantissa, absolute_exponent, 7)
            T.tile.max(mantissa, mantissa, 0)
            T.tile.min(mantissa, mantissa, 1)
            T.tile.add(mantissa, mantissa, scratch)
            T.tile.sub(scratch, absolute_exponent, 15)
            T.tile.max(scratch, scratch, 0)
            T.tile.min(scratch, scratch, 1)
            T.tile.add(mantissa, mantissa, scratch)
            T.tile.mul(mantissa, mantissa, -1)
            T.tile.add(mantissa, mantissa, 3)
            T.tile.max(power, exponent, -22)
            T.tile.sub(power, power, mantissa)
            T.tile.add(step_bits, power, 127)
            T.tile.bitwise_lshift(step_bits, step_bits, 23)
            T.reinterpretcast(step, step_bits, "float")
            T.tile.mul(scratch, power, -1)
            T.tile.add(scratch, scratch, 127)
            T.tile.bitwise_lshift(scratch, scratch, 23)
            T.reinterpretcast(inverse, scratch, "float")
            T.tile.mul(mag, mag, inverse)
            T.tile.add(mag, mag, 0.5)
            T.tile.cast(qi, mag, "CAST_FLOOR", BG * K)
            T.tile.cast(mag, qi, "CAST_NONE", BG * K)
            T.tile.mul(rounded, mag, step)
            T.reinterpretcast(sign_bits, x, "int32_t")
            T.tile.bitwise_rshift(sign_bits, sign_bits, 31)
            T.tile.mul(sign_bits, sign_bits, -1)
            T.tile.bitwise_lshift(sign_bits, sign_bits, 31)
            T.reinterpretcast(scratch, rounded, "int32_t")
            T.tile.add(scratch, scratch, sign_bits)
            T.reinterpretcast(rounded, scratch, "float")
            T.tile.mul(x, rounded, st)
            T.tile.add(x, x, ct)
            T.tile.cast(x16, x, "CAST_RINT", BG * K)
            T.copy(x16, D[pid * BG, 0])

    return main


@lru_cache(maxsize=None)
def _entry(groups):
    kernel = packed(groups, 32)
    adapter = kernel.adapter
    if len(adapter.params) != 4 or adapter.workspace_idx or adapter.dynamic_symbolic_map:
        raise RuntimeError("Unsupported TileLang fixed-output adapter")
    return kernel, adapter._forward_from_prebuild_lib


def run(x, scale, center):
    x = x.contiguous()
    y = torch.empty_like(x)
    a, s, c, d = x.view(-1, 128), scale.view(-1), center.view(-1), y.view(-1, 128)
    groups = a.shape[0]
    with torch.npu.device(x.device):
        stream = torch.npu.current_stream(x.device)
        for tensor in (x, scale, center, y):
            tensor.record_stream(stream)
        for start in range(0, groups, 65535 * 32):
            count = min(65535 * 32, groups - start)
            kernel, forward = _entry(count)
            sl = slice(start, start + count)
            forward(a[sl], s[sl], c[sl], d[sl], stream=stream.npu_stream)
    return y
