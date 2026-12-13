"""Live tile-config override for AITER's mxfp4 MoE GEMMs (A16W4 and A8W4).

The MiMo-V2.6 MoE runs `aiter.ops.triton.moe.moe_op_gemm_a16w4` twice per layer
(fused gate_up+swiglu, then down). Its tile comes from
`get_kernel_config_triton`, keyed `bm<block_m>_n<N>_k<K>` in
`aiter/ops/triton/configs/<arch>/triton/moe/A16W4/DEFAULT.json`; gfx1201 ships
no such file, so `block_m >= 64` falls back to the heuristic, which has no
software pipelining. The A8W4 kernel (mxfp4 x fp8 activations, see
RADIANCE_MXFP4_A8W4_SILU) reads the same layout of table from .../A8W4/.

Env knobs, all off by default:

  RADIANCE_MOE_CFG_FILE=/path/table.json
      A16W4 table. JSON object keyed `bm<block_m>_n<N>_k<K>` (or `"*"` for every
      shape) with any of BLOCK_SIZE_N / BLOCK_SIZE_K / num_warps / num_stages /
      group_m / waves_per_eu / matrix_instr_nonkdim / kpack. Re-read when the
      file's mtime changes, so a running server can be re-tuned without a
      restart. Shapes with no entry (and no `"*"`) keep the aiter default.

  RADIANCE_MOE_A8W4_CFG_FILE=/path/table.json
      Same, for `moe_op_gemm_a8w4`.

  RADIANCE_MOE_CFG="block_n,block_k,num_warps,num_stages"
      Single A16W4 override for every shape; handy for a sweep.

  RADIANCE_MOE_DEBUG=1
      Log the (rows, N, K, block_m) and the final tile once per distinct
      signature, so the served shapes are visible without a profiler.
"""
import json
import os
import sys

DEBUG = os.environ.get("RADIANCE_MOE_DEBUG", "0") == "1"
_CFG_FILE = os.environ.get("RADIANCE_MOE_CFG_FILE", "") or None
_CFG_FILE_A8 = os.environ.get("RADIANCE_MOE_A8W4_CFG_FILE", "") or None
_CFG_INLINE = os.environ.get("RADIANCE_MOE_CFG", "") or None

ENABLED = bool(_CFG_FILE or _CFG_FILE_A8 or _CFG_INLINE)

_KEYS = (
    "BLOCK_SIZE_N",
    "BLOCK_SIZE_K",
    "num_warps",
    "num_stages",
    "group_m",
    "waves_per_eu",
    "matrix_instr_nonkdim",
    "kpack",
)

_cache: dict[str, dict] = {}
_logged = set()


def _inline_table(spec: str) -> dict:
    parts = [int(x) for x in spec.replace(",", " ").split()]
    if len(parts) != 4:
        raise ValueError(
            "RADIANCE_MOE_CFG must be block_n,block_k,num_warps,num_stages"
        )
    bn, bk, warps, stages = parts
    return {"*": {"BLOCK_SIZE_N": bn, "BLOCK_SIZE_K": bk,
                  "num_warps": warps, "num_stages": stages}}


def _table(cfg_file: str | None, inline: str | None = None) -> dict:
    if cfg_file is None:
        return _inline_table(inline) if inline else {}
    try:
        mtime = os.stat(cfg_file).st_mtime
    except OSError:
        return {}
    state = _cache.setdefault(cfg_file, {"mtime": None, "table": {}})
    if mtime != state["mtime"]:
        with open(cfg_file) as f:
            state["table"] = json.load(f)
        state["mtime"] = mtime
    return state["table"]


def _lookup(key: str, cfg_file: str | None, inline: str | None = None) -> dict | None:
    table = _table(cfg_file, inline)
    entry = table.get(key)
    if entry is None:
        entry = table.get("*")
    if not entry:
        return None
    return {k: entry[k] for k in _KEYS if k in entry}


def _log_once(msg: str) -> None:
    if msg in _logged:
        return
    _logged.add(msg)
    sys.stderr.write(f"[radiance.moe_a16w4] {msg}\n")
    sys.stderr.flush()


def _patch(mod, cfg_file: str | None, inline: str | None = None) -> bool:
    if getattr(mod.get_kernel_config_triton, "_radiance_patched", False):
        return False
    orig = mod.get_kernel_config_triton

    def patched(m, n, k, routing_data, *args, **kwargs):
        cfg = orig(m, n, k, routing_data, *args, **kwargs)
        key = f"bm{routing_data.block_m}_n{n}_k{k}"
        override = _lookup(key, cfg_file, inline)
        if override:
            cfg.update(override)
        if DEBUG:
            _log_once(
                f"{mod.__name__.rsplit('.', 1)[-1]} {key} rows={m} -> "
                f"block_n={cfg['block_n']} block_k={cfg['block_k']} "
                f"warps={cfg['num_warps']} stages={cfg['num_stages']} "
                f"group_m={cfg.get('group_m')} split_k={cfg.get('split_k')}"
                + (" [override]" if override else " [aiter default]")
            )
        return cfg

    patched._radiance_patched = True
    mod.get_kernel_config_triton = patched
    return True


def install() -> None:
    from aiter.ops.triton.moe import moe_op_gemm_a16w4 as moe16

    _patch(moe16, _CFG_FILE, _CFG_INLINE)
    if _CFG_FILE_A8:
        from aiter.ops.triton.moe import moe_op_gemm_a8w4 as moe8

        if _patch(moe8, _CFG_FILE_A8):
            _log_once(f"a8w4 table <- {_CFG_FILE_A8}")


if ENABLED or DEBUG:
    try:
        install()
    except Exception as e:  # noqa: BLE001
        sys.stderr.write(f"[radiance.moe_a16w4] install failed: {e!r}\n")
