"""radiance (gfx1201 / RDNA4) custom kernel dispatcher: the single place that picks which kernels vLLM
launches for block-FP8 GEMM, plus the preshuffle-GEMM and tuned unified-attention config hooks. vLLM's
source hooks (installed by patch_radiance_dispatch.py) only delegate here, so routing changes live in
this file instead of a vLLM patch.

The dispatch fns run inside vLLM's torch.compiled region, so they must be dynamo-traceable: plain shape
branches dispatching to registered torch.ops.*, no lru_cache / hasattr / side effects in the hot path.
"""
import math
import os
import sys

import torch

try:
    from vllm.platforms.rocm import on_gfx12x
    GFX12 = bool(on_gfx12x())
except Exception:
    GFX12 = False


# ---- preshuffle GEMM ----
# Shuffle each block-fp8 weight once at load (shuffle_weight + reshape to [N//16, K*16]), transpose the
# act-scale per forward, run AITER's preshuffle kernel. Gated by RADIANCE_PRESHUFFLE=1; when off, weights
# aren't shuffled so the shape-detected route in block_scaled_mm stays a no-op.
PRESHUFFLE = os.environ.get("RADIANCE_PRESHUFFLE", "0") == "1"
try:
    import aiter.ops.triton.gemm.basic.gemm_a8w8_blockscale as _PS
    from aiter.ops.shuffle import shuffle_weight as _shuffle_weight
except Exception:
    _PS = None

_PS_BASE = {"BLOCK_SIZE_K": 128, "num_warps": 4, "num_stages": 1, "waves_per_eu": 2,
            "matrix_instr_nonkdim": 16, "cache_modifier": None, "NUM_KSPLIT": 1}


def _ps_cfg(M, N, K):
    # BM16 for small-M (decode), BM64 for large-M (prefill). The win is the preshuffle layout itself;
    # split-K and larger BN helped in isolation but were neutral-to-worse end to end.
    return {**_PS_BASE, "BLOCK_SIZE_M": (16 if M <= 32 else 64), "BLOCK_SIZE_N": 128, "GROUP_SIZE_M": 8}


if _PS is not None:
    @torch.library.custom_op("radiance::preshuffle_gemm", mutates_args=())
    def preshuffle_gemm(A: torch.Tensor, B: torch.Tensor, As: torch.Tensor,
                        Bs: torch.Tensor, N: int, K: int) -> torch.Tensor:
        # The preshuffle kernel accepts activation-scale strides.  Passing the
        # original scale tensor avoids a physical transpose/contiguous launch
        # for every GEMM while preserving the exact values seen by each lane.
        cfg = _ps_cfg(A.shape[0], N, K)
        return _PS.gemm_a8w8_blockscale_preshuffle(
            A, B, As, Bs, torch.bfloat16, config=cfg,
            is_x_scale_tranposed=False)

    @preshuffle_gemm.register_fake
    def _(A, B, As, Bs, N, K):
        return torch.empty((A.shape[0], N), dtype=torch.bfloat16, device=A.device)


# (N, K) block-FP8 weight shapes where the AITER preshuffle GEMM was measured at least as fast
# as vLLM's generic block-scaled Triton kernel on gfx1201 (R9700), HBM-cold, CUDA-graph replay,
# M=1 (µs generic -> preshuffle): 4096x5376 45.0 -> 38.0, 5120x5376 56.4 -> 46.9, 5376x5376
# 57.5 -> 48.6, 5376x4096 62.7 -> 40.9, 10752x5376 93.5 -> 92.0, 5376x2048 14.5 -> 14.6.
# This is the Gemma-4-31B TP=4 projection set. Other shapes keep the row-major weight so models
# that were not measured here are unaffected. RADIANCE_PRESHUFFLE_ALL=1 shuffles everything.
_PRESHUFFLE_SHAPES = frozenset({
    (10752, 5376), (5376, 5376), (4096, 5376), (5120, 5376), (5376, 2048), (5376, 4096),
})
PRESHUFFLE_ALL = os.environ.get("RADIANCE_PRESHUFFLE_ALL", "0") == "1"


def _skip_preshuffle_for_lora() -> bool:
    """LoRA serving keeps the row-major layout.

    Measured on the Gemma-4-31B TP=4 / rank-128 LoRA setup: preshuffling the block-FP8 weights
    leaves the no-adapter decode step ~4% faster (27.6 ms vs 28.6 ms per token) but makes the
    adapter decode step ~1.8x slower (69 ms vs 38 ms), so with LoRA configured the row-major
    generic kernel is the only sane choice. Set RADIANCE_PRESHUFFLE_LORA=1 to override.
    """
    if os.environ.get("RADIANCE_PRESHUFFLE_LORA", "0") == "1":
        return False
    try:
        from vllm.config import get_current_vllm_config_or_none

        cfg = get_current_vllm_config_or_none()
        return cfg is not None and getattr(cfg, "lora_config", None) is not None
    except Exception:
        return False


def _preshuffle_layer_weight(layer):
    """Rewrite one block-FP8 layer weight into AITER's [N//16, K*16] preshuffle layout.

    Called after the layer's own weight post-processing so the layout rewrite sees the final
    weight/scale pair. No-op for anything that is not a genuine 128-block-scaled FP8 matrix.
    """
    try:
        # DFlash linears already packed by radiance_w4 no longer carry an
        # FP8 weight that the preshuffle hook may transform.
        if getattr(layer, "_radiance_w4", None) is not None:
            return
        if getattr(layer, "_radiance_preshuffled", None) is not None:
            return
        if _skip_preshuffle_for_lora():
            return
        w = getattr(layer, "weight", None)
        ws = getattr(layer, "weight_scale_inv", None)   # block-fp8 scale (deepseek-style name)
        if ws is None:
            ws = getattr(layer, "weight_scale", None)
        if w is None or w.dtype != torch.float8_e4m3fn or w.dim() != 2:
            return
        N, Kk = int(w.shape[0]), int(w.shape[1])
        if not PRESHUFFLE_ALL and (N, Kk) not in _PRESHUFFLE_SHAPES:
            return
        # only genuine 128-block-scaled weights: N,K multiples of 128, weight_scale [N/128, K/128]
        ok = (N % 128 == 0 and Kk % 128 == 0 and ws is not None and ws.dim() == 2
              and int(ws.shape[0]) == N // 128 and int(ws.shape[1]) == Kk // 128)
        if not ok:
            return
        w_sh = _shuffle_weight(w.data, (16, 16))
        if w_sh.numel() != N * Kk:          # shuffle must preserve element count
            sys.stderr.write(f"[radiance] preshuffle skip N={N} K={Kk}: numel {w_sh.numel()} != {N*Kk}\n")
            return
        layer.weight = torch.nn.Parameter(w_sh.reshape(N // 16, Kk * 16).contiguous(), requires_grad=False)
        layer._radiance_preshuffled = (N, Kk)
        layer._radiance_N = N           # true output dim (weight.shape[0] is now N//16)
    except Exception as e:
        sys.stderr.write(f"[radiance] preshuffle skipped a layer: {e!r}\n")


def install_load_hook():
    """Shuffle block-fp8 weights once at load so the preshuffle GEMM route is reachable.

    Wraps both quantization entry points that carry block-FP8 weights: Fp8LinearMethod (the
    `fp8` quant method) and CompressedTensorsW8A8Fp8 (the `compressed-tensors` scheme used by
    the FP8-block checkpoints, e.g. Gemma-4-31B-it-FP8-block). Idempotent; must run before the
    model loads."""
    if not PRESHUFFLE or _PS is None:
        return
    import vllm.model_executor.layers.quantization.fp8 as _f8
    if not getattr(_f8.Fp8LinearMethod, "_radiance_preshuffle_wrapped", False):
        _orig = _f8.Fp8LinearMethod.process_weights_after_loading

        def _wrapped(self, layer):
            _orig(self, layer)
            if not getattr(self, "block_quant", False):
                return
            _preshuffle_layer_weight(layer)

        _f8.Fp8LinearMethod.process_weights_after_loading = _wrapped
        _f8.Fp8LinearMethod._radiance_preshuffle_wrapped = True

    # compressed-tensors block-FP8 scheme (Gemma-4-31B-it-FP8-block). Its own post-processing
    # runs through the fp8_linear kernel, so wrapping the scheme catches every Linear once.
    try:
        from vllm.model_executor.layers.quantization.compressed_tensors.schemes\
            .compressed_tensors_w8a8_fp8 import CompressedTensorsW8A8Fp8 as _CT
        if not getattr(_CT, "_radiance_preshuffle_wrapped", False):
            _orig_ct = _CT.process_weights_after_loading

            def _wrapped_ct(self, layer):
                _orig_ct(self, layer)
                if getattr(self, "weight_block_size", None) != [128, 128]:
                    return
                _preshuffle_layer_weight(layer)

            _CT.process_weights_after_loading = _wrapped_ct
            _CT._radiance_preshuffle_wrapped = True
    except Exception as e:  # pragma: no cover - optional scheme
        sys.stderr.write(f"[radiance] compressed-tensors preshuffle hook skipped: {e!r}\n")

    sys.stderr.write("[radiance] preshuffle weight-shuffle-at-load hook installed\n")
    sys.stderr.flush()


# Tuned large-prefill 2D attention config, keyed by attention head size. Like the block-FP8 GEMM
# configs, each entry only ever applies to the shape it was measured on, so adding a head size can
# never move a head size that is already tuned.
#
#   head_size 256 (Qwen3.6): AITER's BLOCK_M of 64 is already right. Forcing 32 here was measured at
#     +8% TTFT @32K and +14% @64K, i.e. a clear regression; do not "unify" these two entries.
#   head_size 512 (Gemma4 global-attention layers): BLOCK_M 32 instead of 64 is worth -30% TTFT @32K,
#     -38% @64K and -46% @120K. The kernel is occupancy-limited at this head size, not matmul-shape
#     limited: the optimum sits at 8 query rows per warp (BLOCK_M/num_warps), and the same 8 is
#     reached either by halving BLOCK_M or doubling num_warps (64/8 measured -27%). Raising TILE_SIZE
#     does not help at any context length: 32 and 64 both measured slower than 16.
_PREFILL_FILE_STATE = {"mtime": None, "cfg": None}


def _prefill_file_cfg(head_size: int):
    """Live-retunable variant of [[RADIANCE_ATTN_PREFILL_CFG]]: a JSON file, re-read when
    its mtime changes, keyed by head size ("192") or "*". Lets one server sweep tiles
    without a restart, same trick as RADIANCE_MOE_CFG_FILE."""
    path = os.environ.get("RADIANCE_ATTN_PREFILL_FILE", "")
    if not path:
        return None
    try:
        mtime = os.stat(path).st_mtime
    except OSError:
        return None
    if mtime != _PREFILL_FILE_STATE["mtime"]:
        try:
            import json as _json

            with open(path) as f:
                _PREFILL_FILE_STATE["cfg"] = _json.load(f)
            _PREFILL_FILE_STATE["mtime"] = mtime
            sys.stderr.write(f"[radiance] attn prefill cfg <- {path}: "
                             f"{_PREFILL_FILE_STATE['cfg']}\n")
            sys.stderr.flush()
        except Exception as e:  # noqa: BLE001
            sys.stderr.write(f"[radiance] attn prefill cfg read failed: {e!r}\n")
            return None
    cfg = _PREFILL_FILE_STATE["cfg"] or {}
    entry = cfg.get(str(head_size)) or cfg.get("*")
    return dict(entry) if entry else None


def _prefill_env_cfg(head_size: int):
    """RADIANCE_ATTN_PREFILL_CFG override for the large-prefill 2D config, e.g.
    "192:64,8,16,1" (BLOCK_M,num_warps,TILE_SIZE,waves_per_eu[,num_stages]) or
    "64,8,16,1" for every head size. Sweeping helper: [[RADIANCE_ATTN_TUNE]] stays
    the on/off switch, this only replaces the tuned-table lookup."""
    from_file = _prefill_file_cfg(head_size)
    if from_file is not None:
        return from_file
    spec = os.environ.get("RADIANCE_ATTN_PREFILL_CFG", "").strip()
    if not spec:
        return None
    if ":" in spec:
        head, spec = spec.split(":", 1)
        try:
            if int(head) != int(head_size):
                return None
        except ValueError:
            return None
    keys = ("BLOCK_M", "num_warps", "TILE_SIZE", "waves_per_eu", "num_stages")
    cfg = {}
    for k, v in zip(keys, [x.strip() for x in spec.split(",")]):
        if v:
            try:
                cfg[k] = int(v)
            except ValueError:
                return None
    return cfg or None


_PREFILL_2D_BY_HEAD = {
    512: {"TILE_SIZE": 16, "BLOCK_M": 32, "num_warps": 4, "waves_per_eu": 1},
}


# Tuned decode (3D split-KV) geometry for head_size 256 with fp8 Q + fp8 KV, gfx1201.
#
# Two things upstream leaves on the table, both measured in isolation as CUDA-graph replays against
# the shipped config (~/ab/tune3d.py), at 4K-128K context x 1-8 sequences x verify width 1-9:
#
# 1. The split-KV count.  select_3d_config sizes NUM_SEGMENTS_PER_SEQ for the TILE_SIZE it would
#    have used (64), which the override below then replaces with 16 -- so prod inherits a split
#    count computed for a tile 4x larger than the one it runs, off by up to 8x either way. Setting
#    it from the tile count the kernel will actually walk is worth 1.35-1.80x on its own, at every
#    depth and batch size measured, with no shape regressing.
#
# 2. BLOCK_M.  unified_attention derives it from the GQA ratio alone (16 whenever that ratio is
#    <= 16), hence BLOCK_Q = 16 // 6 = 2 here: an MTP verify batch of 9 query tokens is chopped into
#    5 q_blocks per sequence and *each one streams that sequence's whole KV cache*. One 64-row block
#    covers all 9 (BLOCK_Q 10) and reads KV once: 2.03-2.11x at 32K-128K. The catch is row
#    utilisation -- at verify width 6 the wide block is 20% SLOWER than the stock one, because 36 of
#    64 rows are padding. Since the shipped draft schedule runs width 6 at batch 8 and width 9 only
#    at batch 1, both regimes are live, so the widening is gated on utilisation (>= ~80%).
#
# Neither BLOCK_M nor BLOCK_Q is part of the config select_3d_config returns -- the wrapper computes
# them -- so #2 needs the launch shim below rather than a config entry.
_DECODE_3D_HEAD = 256          # only head size these numbers were measured at
_DECODE_3D_MAX_SPLITS = 128    # segm_output is [tokens, heads, splits, 256] fp32; 128 costs ~75 MB
_DECODE_3D_WIDE_ROWS = 0.8     # widen BLOCK_M only if the wide block is at least this full


def _decode_3d_geometry():
    """(num_tokens, num_seqs, num_queries_per_kv, num_kv_heads, all_decode), or None if unreadable.

    select_3d_config is handed the shapes it needs to size a *tile*, but not the batch shape, and
    it is called directly from unified_attention -- whose frame does have it. Reading it there keeps
    the split count and the BLOCK_M decision consistent with the launch that follows in the same
    call, with no cross-call state. Anything unexpected upstream returns None, and the caller then
    keeps the baseline constants.
    """
    try:
        L = sys._getframe(2).f_locals
        return (int(L["q"].shape[0]), int(L["num_seqs"]), int(L["num_queries_per_kv"]),
                int(L["num_kv_heads"]), bool(L["ALL_DECODE"]))
    except Exception:
        return None


def _decode_3d_block_m(geo, head_size):
    """The BLOCK_M to launch with, or None to keep the wrapper's. See note 2 above."""
    if geo is None or head_size != _DECODE_3D_HEAD:
        return None
    ntok, nseq, nqpkv, _, all_decode = geo
    if all_decode or nseq <= 0 or nqpkv <= 0:
        return None
    rows = -(-ntok // nseq) * nqpkv          # rows one 64-row block would have to hold
    if rows > 64 or rows < _DECODE_3D_WIDE_ROWS * 64:
        return None
    return 64


def _decode_3d_splits(max_seqlen_k, tile, prgms):
    """Split count ~ 16 * cbrt(tiles / programs), rounded down to a power of two.

    Fitted to the measured optimum over 16 (depth, batch, verify width) points; worst case 2.2% off
    the best split at any of them, exact at 11 of 16. The two terms are the trade it balances: more
    splits fill the machine, fewer keep each workgroup's Q load and partial-output write amortised
    over enough KV tiles.
    """
    tiles = max(1, -(-int(max_seqlen_k) // int(tile)))
    want = 16.0 * (tiles / max(1, int(prgms))) ** (1.0 / 3.0)
    seg = 1 << max(0, int(math.floor(math.log2(max(1.0, want)))))
    return max(4, min(_DECODE_3D_MAX_SPLITS, seg, 1 << (tiles - 1).bit_length()))


def _install_current_attn_config_hook(ua):
    """Carry the measured settings through AITER's shared config-reader API."""
    original = ua.get_unified_attention_config

    def tuned(op, params, backend="triton", arch=None):
        config = original(op, params, backend=backend, arch=arch)
        # Historical measurements cover equal Q/V heads only. Preserve the
        # upstream config (and mandatory LDS clamp) for new asymmetric shapes.
        if backend != "triton" or params.head_size != params.head_size_v:
            return config
        fp8 = torch.float8_e4m3fn
        two_byte = params.kv_cache_dtype in (torch.bfloat16, torch.float16)
        if op == "attn_3d":
            if params.q_dtype == fp8 and params.kv_cache_dtype == fp8:
                config.update(TILE_SIZE=16, num_warps=4, num_stages=1, waves_per_eu=6)
                if not params.all_decode and params.head_size == _DECODE_3D_HEAD:
                    geometry = (params.num_tokens, params.num_seqs,
                                params.num_queries_per_kv, params.num_kv_heads,
                                params.all_decode)
                    block_m = _decode_3d_block_m(geometry, params.head_size)
                    programs = params.num_2d_prgms
                    config["num_warps"] = 2
                    if block_m is not None:
                        config.update(BLOCK_M=block_m, TILE_SIZE=32, num_warps=4)
                        programs = (params.num_tokens // (block_m // params.num_queries_per_kv)
                                    + params.num_seqs) * params.num_kv_heads
                    config["NUM_SEGMENTS"] = _decode_3d_splits(
                        params.max_seqlen_k, config["TILE_SIZE"], programs
                    )
            elif two_byte and params.head_size == 256:
                config.update(TILE_SIZE=16, num_warps=4, num_stages=2, waves_per_eu=2)
        elif op == "reduce" and params.q_dtype == fp8 and params.kv_cache_dtype == fp8:
            config.update(num_warps=8, num_stages=1, waves_per_eu=2)
        elif op == "attn_2d":
            if two_byte:
                config.update(TILE_SIZE=16, num_warps=4, num_stages=1, waves_per_eu=1)
            elif params.max_seqlen_q >= 256:
                config.update(TILE_SIZE=16, waves_per_eu=1)
                config.update(_PREFILL_2D_BY_HEAD.get(params.head_size, {}))
        return config

    ua.get_unified_attention_config = tuned
    ua._radiance_attn_wrapped = True
    sys.stderr.write("[radiance] AITER shared config-reader tune installed (v0.33)\n")


# ---------------------------------------------------------------------------
# aiter >= 0.1.21: config selection moved to unified_attention_utils. Tuning is a
# post-processing pass over the config dict returned by get_unified_attention_config,
# using the launch's _UAParams directly instead of reading unified_attention's frame.
# ---------------------------------------------------------------------------


def _geo_from_params(params):
    """(num_tokens, num_seqs, num_queries_per_kv, num_kv_heads, all_decode), or None."""
    try:
        return (
            int(params.num_tokens),
            int(params.num_seqs),
            int(params.num_queries_per_kv),
            int(params.num_kv_heads),
            bool(params.all_decode),
        )
    except Exception:
        return None


def _apply_attn_tune_new(op, params, c, logged):
    """Gfx1201 tune over the new get_unified_attention_config result for one op.

    Same intent as the legacy select_3d_config/select_2d_config override: fp8 decode
    gets TILE=16 / stages=1 / the shape-derived split count and, at head 256 when the
    verify batch fills a 64-row block, a widened BLOCK_M; prefill 2D gets the per-dtype
    tile. Only plain (non-shuffled) triton configs are touched.
    """
    head_size = int(getattr(params, "head_size", 0) or 0)
    q_dtype = getattr(params, "q_dtype", None)
    kv_dtype = getattr(params, "kv_cache_dtype", None)
    fp8 = q_dtype == torch.float8_e4m3fn
    fp8_kv = kv_dtype == torch.float8_e4m3fn
    two_byte = kv_dtype in (torch.bfloat16, torch.float16)

    if op == "kv_split":  # 3D decode: the caller takes TILE_SIZE and NUM_SEGMENTS from here
        if fp8 and fp8_kv:
            c["TILE_SIZE"] = 16
            geo = _geo_from_params(params)
            if geo is not None and not geo[4]:
                ntok, nseq, nqpkv, kvh, _ = geo
                block_m = _decode_3d_block_m(geo, head_size)
                prgms = int(getattr(params, "num_2d_prgms", 1) or 1)
                tile = 16
                if block_m is not None:
                    tile = 32
                    prgms = (ntok // max(1, block_m // nqpkv) + nseq) * kvh
                c["TILE_SIZE"] = tile
                c["NUM_SEGMENTS"] = _decode_3d_splits(
                    int(getattr(params, "max_seqlen_k", 0) or 0), tile, prgms
                )
                if not logged[0]:
                    logged[0] = True
                    sys.stderr.write(
                        f"[radiance] decode 3D geometry (aiter>=0.1.21): "
                        f"BLOCK_M={block_m or 'stock'} TILE={tile} splits={c['NUM_SEGMENTS']} "
                        f"seqs={nseq} tokens={ntok} kv={getattr(params, 'max_seqlen_k', 0)}\n")
                    sys.stderr.flush()
        return c

    if op == "attn_3d":  # decode kernel launch config
        if fp8 and fp8_kv:
            c["num_warps"] = 4
            c["num_stages"] = 1
            c["waves_per_eu"] = 6
            geo = _geo_from_params(params)
            if geo is not None and not geo[4] and head_size == _DECODE_3D_HEAD:
                c["num_warps"] = 2
                block_m = _decode_3d_block_m(geo, head_size)
                if block_m is not None:
                    c["num_warps"] = 4
                    c["BLOCK_M"] = block_m
                    c["BLOCK_Q"] = max(1, block_m // max(1, geo[2]))
        return c

    if op == "reduce":
        if fp8 and fp8_kv:
            c["num_warps"] = 8
            c["num_stages"] = 1
            c["waves_per_eu"] = 2
        return c

    if op == "attn_2d":  # prefill / MTP decode-via-2D
        # The per-head-size table is a property of the head width alone (the head-512 entry is an
        # occupancy fix -- 8 query rows per warp -- not a matmul-shape one), so it is a function of
        # head_size and max_seqlen_q, never of the cache dtype. Applying it only on the fp8 path
        # left the Gemma4 global layers on AITER's default BLOCK_M at bf16 KV.
        large_prefill = int(getattr(params, "max_seqlen_q", 0) or 0) >= 256
        if two_byte:
            c["TILE_SIZE"] = 16
            c["num_warps"] = 4
            c["num_stages"] = 1
            c["waves_per_eu"] = 1
        elif large_prefill:
            c["TILE_SIZE"] = 16
            c["waves_per_eu"] = 1
        if large_prefill:
            tuned = _prefill_env_cfg(head_size) or _PREFILL_2D_BY_HEAD.get(head_size)
            if tuned is not None:
                c.update(tuned)
                c["BLOCK_Q"] = max(
                    1, c["BLOCK_M"] // max(1, int(getattr(params, "num_queries_per_kv", 1) or 1))
                )
        return c

    return c


def _install_attn_config_hook_new():
    """Install the tune over unified_attention_utils.get_unified_attention_config.

    Returns True when the aiter >= 0.1.21 layout is present and the hook was installed.
    The callers (unified_attention's triton wrappers) resolve get_unified_attention_config
    as a module global, so the reference is patched on each loaded module that has it.
    """
    try:
        import aiter.ops.triton.utils.unified_attention_utils as UAU
    except Exception:
        return False
    if not hasattr(UAU, "get_unified_attention_config"):
        return False

    targets = []
    for name in ("aiter.ops.triton.attention.unified_attention",
                 "aiter.ops.triton.unified_attention"):
        try:
            targets.append(__import__(name, fromlist=["get_unified_attention_config"]))
        except Exception:
            continue
    for mod in list(sys.modules.values()):
        if mod is not None and getattr(mod, "__name__", "").endswith("unified_attention") \
                and hasattr(mod, "get_unified_attention_config") and mod not in targets:
            targets.append(mod)

    logged = [False]

    def _wrap(orig):
        def _cfg(op, params, backend="triton", arch=None):
            c = orig(op, params, backend=backend, arch=arch)
            if backend != "triton":
                return c
            try:
                return _apply_attn_tune_new(op, params, c, logged)
            except Exception:
                return c
        return _cfg

    patched = 0
    for mod in targets:
        if getattr(mod, "_radiance_attn_tuned", False):
            continue
        orig = getattr(mod, "get_unified_attention_config", None)
        if orig is None:
            continue
        mod.get_unified_attention_config = _wrap(orig)
        mod._radiance_attn_tuned = True
        patched += 1
    if not patched:
        return False
    sys.stderr.write(
        f"[radiance] attn tuned-config override installed (aiter>=0.1.21 path) on "
        f"{patched} module alias{'es' if patched != 1 else ''}\n")
    sys.stderr.flush()
    return True


def install_attn_config_hook():
    """Override AITER's unified-attention config with the gfx1201-tuned one, per dtype, phase and
    head size:
       decode fp8 3D   TILE=16 warps2 stages1 waves6 (reduce warps8/stages1/waves2), plus a
                       shape-derived split-KV count and, at head 256 when the verify batch fills
                       it, a widened BLOCK_M -- see the notes above _decode_3d_geometry
       prefill 2D fp8  TILE=16 waves1  (large prefill only) + the per-head-size table above
       prefill 2D bf16 TILE=16 warps4 stages1 waves1
    Purely a tune: every LDS-fit (correctness) clamp lives in patch_unified_attention_lds.py
    instead, so this cannot make a model fail to start.

    RADIANCE_ATTN_TUNE=0 disables this tune entirely (same code path, so it is a valid
    control for benchmarking)."""
    if os.environ.get("RADIANCE_ATTN_TUNE", "1") != "1":
        sys.stderr.write("[radiance] attn tune DISABLED (RADIANCE_ATTN_TUNE=0)\n")
        sys.stderr.flush()
        return
    # aiter >= 0.1.21 moved config selection to unified_attention_utils; wrap that instead.
    if _install_attn_config_hook_new():
        return
    try:
        import aiter.ops.triton.attention.unified_attention as UA
    except Exception:
        return
    if getattr(UA, "_radiance_attn_wrapped", False):
        return
    FP8 = torch.float8_e4m3fn
    if not hasattr(UA, "select_3d_config"):
        _install_current_attn_config_hook(UA)
        return
    _o3, _o2 = UA.select_3d_config, UA.select_2d_config
    TWO_BYTE = (torch.bfloat16, torch.float16)   # includes --kv-cache-dtype auto

    _k3 = UA.kernel_unified_attention_3d
    pending_block_m = [None]      # set by _s3, consumed by the launch shim in the same call
    logged_decode = [False]       # one line, first verify batch, so a serve shows what it picked

    def _s3(*a, **k):   # decode (3D split-KV)
        ac, rc = _o3(*a, **k)
        head_size = a[0] if len(a) > 0 else k.get("head_size", 0)
        max_seqlen_k = a[2] if len(a) > 2 else k.get("max_seqlen_k", 0)
        num_2d_prgms = a[4] if len(a) > 4 else k.get("num_2d_prgms", 1)
        q_dtype = a[5] if len(a) > 5 else k.get("q_dtype")
        kv_dtype = a[6] if len(a) > 6 else k.get("kv_cache_dtype")
        pending_block_m[0] = None
        if q_dtype == FP8 and kv_dtype == FP8:   # fp8 decode; bf16 3D is handled by the build-time patch
            ac["TILE_SIZE"] = 16; ac["num_warps"] = 4; ac["num_stages"] = 1; ac["waves_per_eu"] = 6
            rc["TILE_SIZE"] = 16; rc["num_warps"] = 8; rc["num_stages"] = 1; rc["waves_per_eu"] = 2
            geo = _decode_3d_geometry()
            # ALL_DECODE is the MTP drafter's own single-token pass. It already runs at ~97% of the
            # DRAM roofline (576 GB/s measured), i.e. there is nothing for a wider block or a
            # different split count to recover, and the rules below -- fitted on verify batches --
            # only cost it ~1%. It keeps the constants it has always had.
            if geo is not None and not geo[4] and head_size == _DECODE_3D_HEAD:
                ac["num_warps"] = 2
                block_m = _decode_3d_block_m(geo, head_size)
                prgms = num_2d_prgms
                if block_m is not None:
                    # the wide block also wants a wider KV tile and twice the warps (16 query
                    # rows per warp either way), and it moves the program count the split rule
                    # sees, since the launch it feeds is the widened one.
                    ntok, nseq, nqpkv, kvh, _ = geo
                    ac["TILE_SIZE"] = rc["TILE_SIZE"] = 32
                    ac["num_warps"] = 4
                    prgms = (ntok // (block_m // nqpkv) + nseq) * kvh
                seg = _decode_3d_splits(max_seqlen_k, ac["TILE_SIZE"], prgms)
                ac["NUM_SEGMENTS_PER_SEQ"] = rc["NUM_SEGMENTS_PER_SEQ"] = seg
                pending_block_m[0] = block_m
                if not logged_decode[0]:
                    logged_decode[0] = True
                    sys.stderr.write(
                        f"[radiance] decode 3D geometry: BLOCK_M={block_m or 'stock'} "
                        f"TILE={ac['TILE_SIZE']} splits={seg} warps={ac['num_warps']} "
                        f"(seqs={geo[1]} tokens={geo[0]} kv={max_seqlen_k})\n")
                    sys.stderr.flush()
        return ac, rc

    class _Wide3D:
        """Launch shim: applies the BLOCK_M _s3 chose, and the grid that follows from it.

        The wrapper's q_block count is an upper bound (sum of floor(len_i / BLOCK_Q) + 1), which
        stays correct for any BLOCK_Q -- blocks past a sequence's query length return immediately --
        so widening only ever shrinks the launch. reduce_segments takes BLOCK_Q too but never uses
        it (its find_seq_idx runs in token mode), so it needs no shim.
        """
        __slots__ = ()

        def __getitem__(self, grid):
            def launch(**kw):
                block_m = pending_block_m[0]
                pending_block_m[0] = None
                if not block_m:
                    return _k3[grid](**kw)
                bq = max(1, block_m // kw["num_queries_per_kv"])
                kw["BLOCK_M"] = block_m
                kw["BLOCK_Q"] = bq
                g = (kw["query_ptr"].shape[0] // bq + int(kw["num_seqs"]), grid[1], grid[2])
                return _k3[g](**kw)
            return launch

    def _s2(*a, **k):   # prefill / MTP decode-via-2D
        c = _o2(*a, **k)
        head_size = a[1] if len(a) > 1 else k.get("head_size", 0)
        max_seqlen_q = a[4] if len(a) > 4 else k.get("max_seqlen_q", 0)
        num_queries_per_kv = a[6] if len(a) > 6 else k.get("num_queries_per_kv", 1)
        kv_dtype = a[9] if len(a) > 9 else k.get("kv_cache_dtype")
        # Same as the aiter >= 0.1.21 path: the per-head-size table depends on the head
        # width, not the cache dtype.
        large_prefill = max_seqlen_q >= 256
        if kv_dtype in TWO_BYTE:                 # bf16/auto KV: warps=4 is decisive on large prefill
            c["TILE_SIZE"] = 16; c["num_warps"] = 4; c["num_stages"] = 1; c["waves_per_eu"] = 1
        elif large_prefill:                      # fp8 large prefill
            c["TILE_SIZE"] = 16; c["waves_per_eu"] = 1
        if large_prefill:
            tuned = _prefill_env_cfg(head_size) or _PREFILL_2D_BY_HEAD.get(head_size)
            if tuned is not None:
                c.update(tuned)
                # BLOCK_Q is derived from BLOCK_M upstream, so it has to follow it here too.
                c["BLOCK_Q"] = max(1, c["BLOCK_M"] // max(1, num_queries_per_kv))
        return c

    # aiter exposes this file under two module names (`aiter.ops.triton.unified_attention` and
    # `aiter.ops.triton.attention.unified_attention`) and executes it once per name, so there are two
    # module objects with two independent copies of these globals. Whichever name a caller imported
    # from decides which copy its `unified_attention` resolves `select_3d_config` in -- and vLLM's
    # main model and its MTP drafter import at different times. Patching only the module imported here
    # left roughly one attention call per engine step on aiter's stock config, at ~5.6 ms a call.
    # Patch every loaded alias, and import the other name so a later import cannot pick up a fresh
    # unpatched copy.
    targets = []
    for name in ("aiter.ops.triton.unified_attention",
                 "aiter.ops.triton.attention.unified_attention"):
        try:
            targets.append(__import__(name, fromlist=["select_3d_config"]))
        except Exception:
            continue
    for mod in sys.modules.values():
        if mod is not None and getattr(mod, "__name__", "").endswith("unified_attention") \
                and hasattr(mod, "select_3d_config") and mod not in targets:
            targets.append(mod)
    if UA not in targets:
        targets.append(UA)

    patched = 0
    for mod in targets:
        if getattr(mod, "_radiance_attn_wrapped", False):
            continue
        mod.select_3d_config = _s3
        mod.select_2d_config = _s2
        mod.kernel_unified_attention_3d = _Wide3D()
        mod._radiance_attn_wrapped = True
        patched += 1
    sys.stderr.write(f"[radiance] attn tuned-config override installed on {patched} module alias"
                     f"{'es' if patched != 1 else ''}\n")
    sys.stderr.flush()


# ---- R4D kernel selection report ----
# Which R4D kernel serves which part of the model is decided by r4d.select(), and every one of
# those calls happens at import time, scattered across five modules, before there is any log a
# reader is following. The library records the questions (see selections() in r4d_module.hip);
# this prints them back once the worker is up, which is the moment a user is actually looking.
#
# It is deliberately the whole log rather than the kernels that were bound: a query that resolved
# to nothing is the more useful line of the two, because it names the constraint that sent this
# model down a fallback path.

def _r4d_report_lines():
    """The selection report as a list of lines, or None when there is nothing to report."""
    import r4d

    rows = r4d.selections()
    if not rows:
        return None
    version = getattr(r4d, "__version__", "?")
    built = len(r4d.kernels())
    hit = sum(1 for r in rows if r["kernel"])
    out = [
        f"R4D kernel selection: libr4d {version}, {built} kernels built, "
        f"{hit} of {len(rows)} queries resolved"
    ]
    # Pad the op names into a column so the queries line up; the query itself is free-form, since
    # each op asks for a different geometry.
    width = max(len(r["op"]) for r in rows)
    for r in rows:
        query = " ".join(f"{k}={v}" for k, v in r["query"].items())
        times = f"  (asked {r['count']}x)" if r["count"] > 1 else ""
        out.append(f"  {r['op']:<{width}}  {query}")
        if r["kernel"]:
            out.append(f"  {'':<{width}}  -> {r['kernel']}{times}")
        else:
            out.append(f"  {'':<{width}}  -> no kernel, fallback runs: {r['reason']}{times}")
    return out


def install_r4d_report():
    """Print the R4D selection report once the model is loaded and the graphs are captured.

    compile_or_warm_up_model is the worker's last init step, so by the time it returns every hook
    has imported and every select() has been made -- including the ones on paths that only resolve
    when a real forward runs. Rank 0 only: the ranks are symmetric and two copies is just noise.

    Gated by RADIANCE_R4D_REPORT (default on). Never fatal: this is a log line, and a serve must
    not fail to start over one."""
    if os.environ.get("RADIANCE_R4D_REPORT", "1") != "1":
        return
    try:
        import r4d  # noqa: F401
    except Exception:
        return      # no library, nothing to report
    from vllm.v1.worker.gpu_worker import Worker

    if getattr(Worker.compile_or_warm_up_model, "_radiance_r4d_report", False):
        return
    _orig = Worker.compile_or_warm_up_model

    def compile_or_warm_up_model(self, *a, **kw):
        result = _orig(self, *a, **kw)
        try:
            if self.rank == 0:
                lines = _r4d_report_lines()
                if lines:
                    sys.stderr.write("".join(f"[radiance] {ln}\n" for ln in lines))
                    sys.stderr.flush()
        except Exception as e:
            sys.stderr.write(f"[radiance] R4D selection report failed: {e!r}\n")
        return result

    compile_or_warm_up_model._radiance_r4d_report = True
    Worker.compile_or_warm_up_model = compile_or_warm_up_model


def install_all():
    """Install every gated radiance runtime hook. Called once per process by the vLLM plugin loader,
    after torch/vllm/aiter are imported but before the model loads. Idempotent; each hook is env-gated."""
    try:
        # Install before preshuffle: both wrap process_weights_after_loading,
        # and the DFlash W4 packer must observe the original quantized weight.
        import radiance_w4
        radiance_w4.install_load_hook()
    except Exception as e:
        sys.stderr.write(f"[radiance] radiance_w4 install failed: {e!r}\n")
    try:
        install_load_hook()
    except Exception as e:
        sys.stderr.write(f"[radiance] install_load_hook failed: {e!r}\n")
    try:
        install_attn_config_hook()
    except Exception as e:
        sys.stderr.write(f"[radiance] install_attn_config_hook failed: {e!r}\n")
    try:
        import radiance_allreduce
        radiance_allreduce.install_custom_ar()   # RADIANCE_USE_R4D_AR (default on)
    except Exception as e:
        sys.stderr.write(f"[radiance] install_custom_ar failed: {e!r}\n")
    try:
        import radiance_drafthead
        radiance_drafthead.install()             # RADIANCE_FAST_DRAFT: 2-bit draft head + exact rerank
    except Exception as e:
        sys.stderr.write(f"[radiance] radiance_drafthead install failed: {e!r}\n")
    try:
        import radiance_moe_a16w4
        radiance_moe_a16w4.install()             # RADIANCE_MOE_CFG[_FILE]: A16W4 MoE tile override
    except Exception as e:
        sys.stderr.write(f"[radiance] radiance_moe_a16w4 install failed: {e!r}\n")
    try:
        import radiance_moe_block_m
        radiance_moe_block_m.install()           # RADIANCE_MOE_BLOCK_M: decouple the MoE tile from mbt
    except Exception as e:
        sys.stderr.write(f"[radiance] radiance_moe_block_m install failed: {e!r}\n")
    try:
        import radiance_vit_attn
        radiance_vit_attn.install()              # gfx12x, needs the R4D library
    except Exception as e:
        sys.stderr.write(f"[radiance] radiance_vit_attn install failed: {e!r}\n")
    try:
        install_r4d_report()                     # RADIANCE_R4D_REPORT (default on)
    except Exception as e:
        sys.stderr.write(f"[radiance] install_r4d_report failed: {e!r}\n")


# ---- block-FP8 GEMM dispatch ----
# RADIANCE_FP8_GEMM_MODE: auto (default, shape table) | vllm (generic Triton, ignores M) |
# aiter (AITER split-K for every M) | preshuffle (AITER preshuffle; needs the load hook).
FP8_GEMM_MODE = os.environ.get("RADIANCE_FP8_GEMM_MODE", "auto")

# (N, K) shapes where AITER's split-K Triton blockscale GEMM beats vLLM's generic block-scaled
# Triton kernel at decode-sized M. Measured on gfx1201 (R9700), TP=4 Gemma4 projections, in
# CUDA-graph replay so Python launch cost is out of the picture. The fork previously routed *every*
# M<=8 GEMM to AITER, but on these shapes AITER loses everywhere (M=1, µs: gup 70 vs 37,
# down 40 vs 29, qkv 33 vs 26, o 25 vs 17) and only converges with the generic kernel at M>=16.
# Keep this empty unless a re-measurement on a new shape set shows a win; `auto` then falls back
# to the generic kernel for all M.
_AITER_SPLITK_WIN_SHAPES: frozenset[tuple[int, int]] = frozenset()


def block_scaled_mm(kernel, A, B, As, Bs):
    """W8A8 block-FP8 GEMM (per-128-block scales) on gfx1201.

    Default (`RADIANCE_FP8_GEMM_MODE=auto`): preshuffled weights take the AITER preshuffle route and
    everything else uses vLLM's generic block-scaled Triton kernel, which is the fastest measured
    path for the Gemma4 decode/prefill shapes on this GPU. Set the env knob to `aiter` to restore
    the old M<=8 split-K routing."""
    M = A.shape[0]
    if GFX12 and _PS is not None and B.shape[1] == A.shape[1] * 16:   # preshuffled weight
        N = B.shape[0] * 16
        return torch.ops.radiance.preshuffle_gemm(A, B, As, Bs, N, A.shape[1])
    if GFX12 and FP8_GEMM_MODE == "aiter":
        return torch.ops.vllm.rocm_aiter_triton_gemm_a8w8_blockscale(
            A, B, As, Bs, kernel.config.out_dtype)
    if GFX12 and FP8_GEMM_MODE == "auto" and M <= 8 and (B.shape[0], B.shape[1]) in _AITER_SPLITK_WIN_SHAPES:
        return torch.ops.vllm.rocm_aiter_triton_gemm_a8w8_blockscale(
            A, B, As, Bs, kernel.config.out_dtype)
    return torch.ops.vllm.w8a8_triton_block_scaled_mm_func(
        A, B, As, Bs, list(kernel.weight_group_shape), kernel.config.out_dtype)
