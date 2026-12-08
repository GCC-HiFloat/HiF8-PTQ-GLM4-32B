"""HIF8 float QDQ kernels, separated by parameter layout; no GEMM replacement."""
import torch
import triton
import triton.language as tl


@triton.jit
def _round_hif8(z):
    z = tl.minimum(tl.maximum(z, -32768.0), 32768.0)
    mag = tl.abs(z)
    exponent = (mag.to(tl.int32, bitcast=True) >> 23) - 127
    ae = tl.abs(exponent)
    mantissa = tl.where(ae <= 3, 3, tl.where(ae <= 7, 2, tl.where(ae <= 15, 1, 0)))
    power = tl.maximum(exponent, -22) - mantissa
    step = ((power + 127) << 23).to(tl.float32, bitcast=True)
    rounded = tl.floor(tl.div_rn(mag, step) + 0.5) * step
    rounded = tl.where(mag < 0.00000011920928955078125, 0.0, rounded)
    rounded = tl.minimum(rounded, 32768.0)
    return tl.where(z < 0, -rounded, rounded)


@triton.jit
def _scalar_qdq(X, S, C, Y, N, CENTER: tl.constexpr, B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    x = tl.load(X + i, i < N, 0).to(tl.float32)
    s = tl.load(S)
    c = tl.load(C) if CENTER else 0.0
    y = _round_hif8(tl.div_rn(x - c, s)) * s + c
    tl.store(Y + i, y, i < N)


@triton.jit
def _row_qdq(X, S, C, Y, N, WIDTH: tl.constexpr, CENTER: tl.constexpr, B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    row = i // WIDTH
    x = tl.load(X + i, i < N, 0).to(tl.float32)
    s = tl.load(S + row, i < N, 1)
    c = tl.load(C + row, i < N, 0) if CENTER else 0.0
    y = _round_hif8(tl.div_rn(x - c, s)) * s + c
    tl.store(Y + i, y, i < N)


@triton.jit
def _channel_qdq(X, S, C, Y, N, CHANNELS: tl.constexpr,
                 STRIDE: tl.constexpr, CENTER: tl.constexpr, B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    channel = i // STRIDE % CHANNELS
    x = tl.load(X + i, i < N, 0).to(tl.float32)
    s = tl.load(S + channel, i < N, 1)
    c = tl.load(C + channel, i < N, 0) if CENTER else 0.0
    y = _round_hif8(tl.div_rn(x - c, s)) * s + c
    tl.store(Y + i, y, i < N)


@triton.jit
def _masked_row_qdq(X, S, C, MASK, Y, N, WIDTH: tl.constexpr,
                    CENTER: tl.constexpr, B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    row = i // WIDTH
    valid = tl.load(MASK + i, i < N, 0) != 0
    x = tl.load(X + i, (i < N) & valid, 0).to(tl.float32)
    s = tl.load(S + row, i < N, 1)
    c = tl.load(C + row, i < N, 0) if CENTER else 0.0
    y = _round_hif8(tl.div_rn(x - c, s)) * s + c
    tl.store(Y + i, tl.where(valid, y, 0.0), i < N)


@triton.jit
def _expert_qdq(X, S, C, GROUPS, Y, N, WIDTH: tl.constexpr,
                PER_CHANNEL: tl.constexpr, CENTER: tl.constexpr, B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    expert = tl.load(GROUPS + i // WIDTH, i < N, 0)
    parameter = expert * WIDTH + i % WIDTH if PER_CHANNEL else expert
    x = tl.load(X + i, i < N, 0).to(tl.float32)
    s = tl.load(S + parameter, i < N, 1)
    c = tl.load(C + parameter, i < N, 0) if CENTER else 0.0
    y = _round_hif8(tl.div_rn(x - c, s)) * s + c
    tl.store(Y + i, y, i < N)


@triton.jit
def _round_values(X, Y, N, B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    x = tl.load(X + i, i < N, 0).to(tl.float32)
    tl.store(Y + i, _round_hif8(x), i < N)


def scalar_qdq(x, scale, center=0.0):
    x = x.contiguous()
    y = torch.empty_like(x)
    with torch.npu.device(x.device):
        _scalar_qdq[(triton.cdiv(x.numel(), 4096),)](
            x, scale, center, y, x.numel(), isinstance(center, torch.Tensor), 4096, enable_fp_fusion=False)
    return y


def row_qdq(x, scale, center=0.0):
    if x.numel() > 65535 * 2048:
        width = x.numel() // scale.numel()
        rows = x.reshape(-1, width)
        scales = scale.reshape(-1, 1)
        centers = center.reshape(-1, 1) if isinstance(center, torch.Tensor) else center
        step = 65535 * 2048 // width
        return torch.cat([row_qdq(rows[i:i+step], scales[i:i+step],
                                  centers[i:i+step] if isinstance(centers, torch.Tensor) else centers)
                          for i in range(0, len(rows), step)]).reshape(x.shape)
    x = x.contiguous()
    y = torch.empty_like(x)
    with torch.npu.device(x.device):
        _row_qdq[(triton.cdiv(x.numel(), 2048),)](
            x, scale, center, y, x.numel(), x.numel() // scale.numel(),
            isinstance(center, torch.Tensor), 2048, enable_fp_fusion=False)
    return y


def channel_qdq(x, scale, center, axis):
    x = x.contiguous()
    y = torch.empty_like(x)
    with torch.npu.device(x.device):
        _channel_qdq[(triton.cdiv(x.numel(), 2048),)](
            x, scale, center, y, x.numel(), x.shape[axis], x.stride(axis),
            isinstance(center, torch.Tensor), 2048, enable_fp_fusion=False)
    return y


def masked_row_qdq(x, scale, center, valid_mask):
    x, valid_mask = x.contiguous(), valid_mask.contiguous()
    y = torch.empty_like(x)
    with torch.npu.device(x.device):
        _masked_row_qdq[(triton.cdiv(x.numel(), 2048),)](
            x, scale, center, valid_mask, y, x.numel(), x.numel() // scale.numel(),
            isinstance(center, torch.Tensor), 2048, enable_fp_fusion=False)
    return y


def expert_qdq(x, scale, center, groups, per_channel):
    x = x.contiguous()
    y = torch.empty_like(x)
    with torch.npu.device(x.device):
        _expert_qdq[(triton.cdiv(x.numel(), 2048),)](
            x, scale, center, groups, y, x.numel(), x.shape[-1], per_channel,
            isinstance(center, torch.Tensor), 2048, enable_fp_fusion=False)
    return y


def round_values(x):
    flat = x.contiguous().view(-1)
    y = torch.empty_like(flat, dtype=torch.float32)
    with torch.npu.device(x.device):
        for start in range(0, flat.numel(), 65535 * 4096):
            source = flat[start:start + 65535 * 4096]
            _round_values[(triton.cdiv(source.numel(), 4096),)](
                source, y[start:start+source.numel()], source.numel(), 4096, enable_fp_fusion=False)
    return y.reshape(x.shape)


@triton.jit
def _std_scale(MEAN, VAR, SCALE, N, MULTIPLIER: tl.constexpr,
               ASYMMETRIC: tl.constexpr, B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    mean = tl.load(MEAN + i, i < N, 0)
    var = tl.load(VAR + i, i < N, 0)
    s = tl.sqrt(tl.maximum(var, 0.0)) * MULTIPLIER
    fallback = 0.0 if ASYMMETRIC else tl.abs(mean) / 32768.0
    s = tl.where(s > 0, s, fallback)
    tl.store(SCALE + i, tl.where(s > 0, s, 1.0), i < N)


def std_scale(mean, variance, multiplier, asymmetric):
    scale = torch.empty_like(mean)
    with torch.npu.device(mean.device):
        _std_scale[(triton.cdiv(mean.numel(), 512),)](
            mean, variance, scale, mean.numel(), multiplier, asymmetric, 512, enable_fp_fusion=False)
    return scale


@triton.jit
def _row_range(X, SCALE, CENTER, WIDTH: tl.constexpr, ASYMMETRIC: tl.constexpr,
               B: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, B)
    x = tl.load(X + row * WIDTH + col, col < WIDTH, 0).to(tl.float32)
    if ASYMMETRIC:
        lo = tl.minimum(tl.min(x, 0), 0.0) / 2.0
        hi = tl.maximum(tl.max(x, 0), 0.0) / 2.0
        tl.store(CENTER + row, lo + hi)
        radius = hi - lo
    else:
        radius = tl.max(tl.abs(x), 0)
    s = radius / 32768.0
    tl.store(SCALE + row, tl.where(s > 0, s, 1.0))


def row_range(x, asymmetric):
    x = x.contiguous()
    width = x.numel() // x.shape[0]
    scale = torch.empty((x.shape[0],) + (1,) * (x.ndim-1), device=x.device, dtype=torch.float32)
    center = torch.empty_like(scale) if asymmetric else 0.0
    with torch.npu.device(x.device):
        _row_range[(x.shape[0],)](x, scale, center, width, asymmetric, triton.next_power_of_2(width),
                                enable_fp_fusion=False)
    return center, scale


@triton.jit
def _group_fixed_qdq(X, S, C, Y, CHANNELS: tl.constexpr, GROUPS: tl.constexpr,
                     GROUP: tl.constexpr, CENTER: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    group = tl.program_id(1)
    lanes = tl.arange(0, BLOCK)
    cols = group * GROUP + lanes
    valid = (lanes < GROUP) & (cols < CHANNELS)
    x = tl.load(X + row * CHANNELS + cols, valid, 0.0).to(tl.float32)
    scale = tl.load(S + row * GROUPS + group)
    center = tl.load(C + row * GROUPS + group) if CENTER else 0.0
    y = _round_hif8(tl.div_rn(x - center, scale)) * scale + center
    tl.store(Y + row * CHANNELS + cols, y, valid)


def group_qdq(x, scale, center, group_size):
    x = x.contiguous()
    y = torch.empty_like(x)
    rows, channels = x.shape[0], x.shape[-1]
    groups = scale.shape[1]
    center = center if torch.is_tensor(center) else 0.0
    block = triton.next_power_of_2(group_size)
    step = max(1, 65535 // groups)
    with torch.npu.device(x.device):
        for start in range(0, rows, step):
            sl = slice(start, start + step)
            _group_fixed_qdq[(min(step, rows - start), groups)](
                x[sl], scale[sl], center[sl] if torch.is_tensor(center) else center, y[sl],
                channels, groups, group_size, torch.is_tensor(center), block, enable_fp_fusion=False)
    return y


@triton.jit
def _sample_channel_std_qdq(X, MEAN, VAR, Y, LENGTH, CHANNELS: tl.constexpr,
                             MULTIPLIER: tl.constexpr, ASYMMETRIC: tl.constexpr,
                             BT: tl.constexpr, BC: tl.constexpr):
    tokens = tl.program_id(0) * BT + tl.arange(0, BT)
    channels = tl.program_id(1) * BC + tl.arange(0, BC)
    sample = tl.program_id(2)
    mean = tl.load(MEAN + sample * CHANNELS + channels, channels < CHANNELS, 0)
    variance = tl.load(VAR + sample * CHANNELS + channels, channels < CHANNELS, 0)
    center = mean if ASYMMETRIC else 0.0
    scale = tl.sqrt(tl.maximum(variance, 0.0)) * MULTIPLIER
    fallback = 0.0 if ASYMMETRIC else tl.abs(mean) / 32768.0
    scale = tl.where(scale > 0, scale, fallback)
    scale = tl.where(scale > 0, scale, 1.0)
    offsets = (sample * LENGTH + tokens[:, None]) * CHANNELS + channels[None, :]
    valid = (tokens[:, None] < LENGTH) & (channels[None, :] < CHANNELS)
    x = tl.load(X + offsets, valid, 0).to(tl.float32)
    c = center[None, :] if ASYMMETRIC else 0.0
    y = _round_hif8(tl.div_rn(x - c, scale[None, :])) * scale[None, :] + c
    tl.store(Y + offsets, y, valid)


@triton.jit
def _row_std_qdq(X, MEAN, VAR, Y, ROWS, WIDTH: tl.constexpr,
                 MULTIPLIER: tl.constexpr, ASYMMETRIC: tl.constexpr,
                 BR: tl.constexpr, BC: tl.constexpr):
    rows = tl.program_id(0) * BR + tl.arange(0, BR)
    cols = tl.program_id(1) * BC + tl.arange(0, BC)
    mean = tl.load(MEAN + rows, rows < ROWS, 0)
    variance = tl.load(VAR + rows, rows < ROWS, 0)
    center = mean if ASYMMETRIC else 0.0
    scale = tl.sqrt(tl.maximum(variance, 0.0)) * MULTIPLIER
    fallback = 0.0 if ASYMMETRIC else tl.abs(mean) / 32768.0
    scale = tl.where(scale > 0, scale, fallback)
    scale = tl.where(scale > 0, scale, 1.0)
    offsets = rows[:, None] * WIDTH + cols[None, :]
    valid = (rows[:, None] < ROWS) & (cols[None, :] < WIDTH)
    x = tl.load(X + offsets, valid, 0).to(tl.float32)
    c = center[:, None] if ASYMMETRIC else 0.0
    y = _round_hif8(tl.div_rn(x - c, scale[:, None])) * scale[:, None] + c
    tl.store(Y + offsets, y, valid)


def std_qdq(x, mean, variance, multiplier, asymmetric, *, layout, axis=0,
            sample_length=0, block=None):
    x = x.contiguous()
    mean, variance = mean.contiguous(), variance.contiguous()
    y = torch.empty_like(x)
    if block is None:
        block = 2048 if layout == 3 and x.numel() >= 2097152 else 1024
    if layout == 3 or (layout == 1 and axis == x.ndim - 1):
        channels = x.shape[-1]
        length = sample_length if layout == 3 else x.numel() // channels
        batch = x.numel() // (length * channels)
        bt, bc = block // 64, 64
        with torch.npu.device(x.device):
            _sample_channel_std_qdq[(triton.cdiv(length, bt), triton.cdiv(channels, bc), batch)](
                x, mean, variance, y, length, channels, multiplier, asymmetric, bt, bc,
                enable_fp_fusion=False)
        return y
    if layout == 0:
        width = x.numel() // mean.numel()
        br, bc = 4, min(256, triton.next_power_of_2(width))
        with torch.npu.device(x.device):
            _row_std_qdq[(triton.cdiv(mean.numel(), br), triton.cdiv(width, bc))](
                x, mean, variance, y, mean.numel(), width, multiplier, asymmetric, br, bc,
                enable_fp_fusion=False)
        return y
    raise ValueError("Fused standard-deviation QDQ expects rows or last-axis channels")
