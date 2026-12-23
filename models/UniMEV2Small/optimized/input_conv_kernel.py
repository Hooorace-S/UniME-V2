import triton
import triton.language as tl

from models.optimized.kernel_typing import ConstexprInt


@triton.jit
def flatten27(arg_X, arg_W, out_ptr0):
    BLOCK_M: ConstexprInt = 256
    BLOCK_N: ConstexprInt = 16
    BLOCK_K: ConstexprInt = 32
    CHANNELS: ConstexprInt = 16
    row = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    channel = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    spatial = tl.arange(0, BLOCK_K)
    batch = row // 884736
    depth = (row // 9216) % 96
    height = (row // 96) % 96
    width = row % 96
    kernel_depth = spatial // 9
    kernel_height = (spatial // 3) % 3
    kernel_width = spatial % 3
    input_offsets = (
        batch[:, None] * 941192
        + (depth[:, None] + kernel_depth[None, :]) * 9604
        + (height[:, None] + kernel_height[None, :]) * 98
        + width[:, None]
        + kernel_width[None, :]
    )
    input_values = tl.load(
        arg_X + input_offsets,
        mask=(row[:, None] < 3538944) & (spatial[None, :] < 27),
        other=0.0,
    )
    weight_offsets = channel[None, :] * 27 + spatial[:, None]
    weight_values = tl.load(
        arg_W + weight_offsets,
        mask=(spatial[:, None] < 27) & (channel[None, :] < CHANNELS),
        other=0.0,
    )
    accumulated = tl.dot(
        input_values, weight_values, allow_tf32=False, out_dtype=tl.float32
    )
    output_offsets = row[:, None] * CHANNELS + channel[None, :]
    tl.store(
        out_ptr0 + output_offsets,
        accumulated,
        mask=(row[:, None] < 3538944) & (channel[None, :] < CHANNELS),
    )
