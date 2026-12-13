"""Live tile-config override for AITER's A16W4 (mxfp4 x bf16) MoE GEMM.

The MiMo-V2.6 MoE runs `aiter.ops.triton.moe.moe_op_gemm_a16w4` twice per layer
(fused gate_up+swiglu, then down). Its tile comes from
`get_kernel_config_triton`, keyed `bm<block_m>_n<N>_k<K>` in
`aiter/ops/triton/configs/<arch>/triton/moe/A16W4/DEFAULT.json`; gfx1201 ships
no such file, so `block_m >= 64` falls back to the heuristic default
(`block_n=512, block_k=256, num_stages=1, num_warps=8`), which has no software
pipelining.

Two env knobs, both off by default:

  RADIANCE_MOE_CFG_FILE=/path/table.json
      JSON object keyed `bm<block_m>_n<N>_k<K>` (or `"*"` for every shape) with
      any of BLOCK_SIZE_N / BLOCK_SIZE_K / num_warps / num_stages /
      group_m / waves_per_eu / matrix_instr_nonkdim / kpack. Re-read when the
      file's mtime changes, so a running server can be re-tuned without a
      restart. Shapes with no entry (and no `"*"`) keep the aiter default.

  RADIANCE_MOE_CFG="block_n,block_k,num_warps,num_stages"
      Single override for every shape; handy for a sweep.

  RADIANCE_MOE_DEBUG=1
      Log the (rows, N, K, block_m) and the final tile once per distinct
      signature, so the served shapes are visible without a profiler.
"""
import json
import os
import sys

DEBUG = os.environ.get("RADIANCE_MOE_DEBUG", "0") == "1"
_CFG_FILE = os.environ.get("RADIANCE_MOE_CFG_FILE", "") or None
_CFG_INLINE = os.environ.get("RADIANCE_MOE_CFG", "") or None

ENABLED = bool(_CFG_FILE or _CFG_INLINE)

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

_cache = {"mtime": None, "table": {}}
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


def _table() -> dict:
    if _CFG_FILE is None:
        return _inline_table(_CFG_INLINE) if _CFG_INLINE else {}
    try:
        mtime = os.stat(_CFG_FILE).st_mtime
    except OSError:
        return {}
    if mtime != _cache["mtime"]:
        with open(_CFG_FILE) as f:
            table = json.load(f)
        _cache["mtime"] = mtime
        _cache["table"] = table
    return _cache["table"]


def _lookup(key: str) -> dict | None:
    table = _table()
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


def install() -> None:
    from aiter.ops.triton.moe import moe_op_gemm_a16w4 as moe16

    if getattr(moe16.get_kernel_config_triton, "_radiance_patched", False):
        return
    orig = moe16.get_kernel_config_triton

    def patched(m, n, k, routing_data):
        cfg = orig(m, n, k, routing_data)
        key = f"bm{routing_data.block_m}_n{n}_k{k}"
        override = _lookup(key)
        if override:
            cfg.update(override)
        if DEBUG:
            _log_once(
                f"{key} rows={m} -> block_n={cfg['block_n']} block_k={cfg['block_k']} "
                f"warps={cfg['num_warps']} stages={cfg['num_stages']} "
                f"group_m={cfg.get('group_m')} split_k={cfg.get('split_k')}"
                + (" [override]" if override else " [aiter default]")
            )
        return cfg

    patched._radiance_patched = True
    moe16.get_kernel_config_triton = patched


if ENABLED or DEBUG:
    try:
        install()
    except Exception as e:  # noqa: BLE001
        sys.stderr.write(f"[radiance.moe_a16w4] install failed: {e!r}\n")
