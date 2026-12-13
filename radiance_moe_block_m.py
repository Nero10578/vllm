"""Decouple the MoE routing tile (`block_m`) from the prefill chunk size.

WHY. aiter's `routing()` derives the expert-block tile from the request shape:

    block_m = clamp(next_pow2(num_tokens * topk // n_experts), 16, 128)

so `--max-num-batched-tokens` silently doubles as the MoE tile selector:

    mbt      1024    1536    2048    4096
    tokens/expert  32      48      64     128
    block_m        32      64      64     128

On gfx1201 the `block_m=32` tile is ~1.35x faster per token than 64/128 for this
checkpoint's shapes (see radiance/configs/moe-a16w4/gfx1201.json), which is why
mbt=1024 wins overall. That coupling is unfortunate in both directions: a
scheduling knob cannot be tuned without changing the MoE kernel, and a big chunk
(fewer, longer steps; better attention tiling at 100k+) drags the MoE tile along.

WHAT. `RADIANCE_MOE_BLOCK_M=<16|32|64|128>` caps the routing tile, so chunks
larger than the cap keep the small-expert-block code path. The cap is applied
consistently to the sorted/padded expert offsets AND to `RoutingData.block_m`,
which is the dispatch key `get_kernel_config_triton` uses, so the two cannot
disagree.

`block_m` must stay a power of two (routing uses `log2_power_of_two`); the cap is
rounded down to one, and clamped to [16, 128]. Only MoE layers route through
this function, so decode (block_m=16) is unaffected.

Default off: unset/empty/0 leaves aiter's heuristic alone.
"""
import os
import sys

_ENV = "RADIANCE_MOE_BLOCK_M"
_CAP = 0
_LOG = os.environ.get("RADIANCE_MOE_DEBUG", "0") == "1"


def _log(msg):
    if _LOG:
        sys.stderr.write(f"[radiance.moe_block_m] {msg}\n")
        sys.stderr.flush()


def _parse(spec: str) -> int:
    try:
        v = int(spec)
    except ValueError:
        return 0
    if v <= 0:
        return 0
    v = min(max(v, 16), 128)
    if v & (v - 1):
        v = 1 << (v.bit_length() - 1)  # round down to a power of two
    return v


def _cap(block_m: int) -> int:
    global _CAP
    if _CAP <= 0 or block_m <= _CAP:
        return block_m
    _log(f"block_m {block_m} -> {_CAP}")
    return _CAP


def install() -> bool:
    """Patch aiter's routing to honour RADIANCE_MOE_BLOCK_M. Idempotent."""
    global _CAP
    _CAP = _parse(os.environ.get(_ENV, ""))
    if _CAP <= 0:
        return False

    try:
        from aiter.ops.triton.moe.moe_routing import routing as R
    except ImportError:  # older aiter layout
        from aiter.ops.triton.moe_routing import routing as R

    if getattr(R, "_radiance_block_m_patched", False):
        return True

    orig_sort = R.sort_tokens
    orig_sort_fused = R.sort_tokens_fused
    orig_routing_data = R.RoutingData

    # block_m is the 5th positional arg of both sort helpers.
    def _wrap_sort(fn):
        def wrapped(expt_scal, expt_indx, n_expts_tot, bitmatrix, block_m,
                    HIST_BLOCK_M):
            return fn(expt_scal, expt_indx, n_expts_tot, bitmatrix,
                      _cap(block_m), HIST_BLOCK_M)

        return wrapped

    class _CappedRoutingData(orig_routing_data):  # type: ignore[misc, valid-type]
        def __init__(self, block_m, *args, **kwargs):
            if "block_m" in kwargs:
                kwargs["block_m"] = _cap(kwargs["block_m"])
                super().__init__(*args, **kwargs)
            else:
                super().__init__(_cap(block_m), *args, **kwargs)

    R.sort_tokens = _wrap_sort(orig_sort)
    R.sort_tokens_fused = _wrap_sort(orig_sort_fused)
    R.RoutingData = _CappedRoutingData
    R._radiance_block_m_patched = True
    _log(f"installed, cap={_CAP}")
    return True
