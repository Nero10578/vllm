# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Host shared-memory cache for CPU LoRA adapter tensors.

Data parallel and tensor parallel deployments run one worker process per
GPU. Each worker otherwise loads its own CPU copy of every adapter, so host
RAM grows with the number of local workers. This module lets the first
worker load an adapter and publish its tensors to a file-backed mapping;
the remaining workers map the same physical pages and only keep their own
GPU slots.

The cache stores a pre-merge `LoRAModel`. Scaling is folded into `lora_b`
during publication so readers can use the tensors read-only and
`LoRALayerWeights.optimize` becomes a no-op.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import mmap
import os
import shutil
import struct
import tempfile
import threading
import time
import uuid
import weakref
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import torch

from vllm.logger import init_logger
from vllm.lora.lora_model import LoRAModel
from vllm.lora.lora_weights import (
    LoRAFullModuleWeights,
    LoRALayerWeights,
    PackedLoRALayerWeights,
)
from vllm.platforms import current_platform
from vllm.utils.host_memory import exclude_from_core_dump
from vllm.utils.platform_utils import is_pin_memory_available

if TYPE_CHECKING:
    from vllm.config.lora import LoRAConfig

try:
    import fcntl
except ImportError:  # pragma: no cover - Windows
    fcntl = None

try:
    import msvcrt
except ImportError:  # pragma: no cover - POSIX
    msvcrt = None

logger = init_logger(__name__)

_SCHEMA_VERSION = 1
_MAGIC = b"VLLMLORC"
_HEADER = struct.Struct("<8sIIQQQQQQ")
_DATA_OFFSET = mmap.PAGESIZE
_TENSOR_ALIGN = 256
_WEIGHT_FILES = ("adapter_model.safetensors", "adapter_model.bin", "adapter_model.pt")
_DEFAULT_WAIT_SECONDS = 600.0
_POLL_INTERVAL_SECONDS = 0.05
_STALE_ENTRY_GRACE_SECONDS = 60.0
_STALE_TMP_GRACE_SECONDS = 3600.0

# O_CLOEXEC is missing on some platforms.
_O_CLOEXEC = getattr(os, "O_CLOEXEC", 0)


class SharedCacheError(RuntimeError):
    """Raised when a shared cache file cannot be created or read."""


def _align(value: int, alignment: int) -> int:
    return (value + alignment - 1) // alignment * alignment


def _dtype_name(dtype: torch.dtype) -> str:
    return str(dtype).removeprefix("torch.")


def _dtype_from_name(name: str) -> torch.dtype:
    dtype = getattr(torch, name, None)
    if not isinstance(dtype, torch.dtype):
        raise SharedCacheError(f"Unsupported tensor dtype in shared cache: {name!r}")
    return dtype


def _stat_signature(path: str) -> list[int]:
    stat = os.stat(path)
    return [
        int(stat.st_ino),
        int(stat.st_size),
        int(stat.st_mtime_ns),
        int(stat.st_ctime_ns),
    ]


def _select_weight_file(lora_path: str) -> str | None:
    for name in _WEIGHT_FILES:
        path = os.path.join(lora_path, name)
        if os.path.isfile(path):
            return path
    return None


def _user_tag() -> str:
    if hasattr(os, "getuid"):
        user = str(os.getuid())
    else:  # pragma: no cover - Windows
        user = os.environ.get("USERNAME") or os.environ.get("USER") or "default"
    return hashlib.sha256(user.encode("utf-8")).hexdigest()[:12]


def _default_cache_dir() -> str:
    if os.path.isdir("/dev/shm"):
        return f"/dev/shm/vllm-lora-cache-{_user_tag()}"
    return os.path.join(tempfile.gettempdir(), f"vllm-lora-cache-{_user_tag()}")


class _KeyLock:
    """Cross-process exclusive lock for one cache key."""

    def __init__(self, path: str) -> None:
        self._path = path
        self._fd: int | None = None

    def acquire(self, blocking: bool = False) -> bool:
        self._fd = os.open(
            self._path,
            os.O_RDWR | os.O_CREAT | _O_CLOEXEC,
            0o600,
        )
        try:
            if fcntl is not None:
                flags = fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB)
                fcntl.flock(self._fd, flags)
            elif msvcrt is not None:  # pragma: no cover - Windows
                if os.fstat(self._fd).st_size == 0:
                    os.write(self._fd, b"\0")
                os.lseek(self._fd, 0, os.SEEK_SET)
                mode = msvcrt.LK_LOCK if blocking else msvcrt.LK_NBLCK
                msvcrt.locking(self._fd, mode, 1)
            return True
        except OSError:
            self.release()
            return False

    def release(self) -> None:
        if self._fd is None:
            return
        try:
            if fcntl is not None:
                fcntl.flock(self._fd, fcntl.LOCK_UN)
            elif msvcrt is not None:  # pragma: no cover - Windows
                os.lseek(self._fd, 0, os.SEEK_SET)
                msvcrt.locking(self._fd, msvcrt.LK_UNLCK, 1)
        except OSError:
            pass
        try:
            os.close(self._fd)
        finally:
            self._fd = None


class SharedLoRAEntry:
    """A mapped, optionally pinned shared LoRA tensor region."""

    def __init__(
        self,
        path: str,
        mm: mmap.mmap,
        data_offset: int,
        data_size: int,
        manifest: dict[str, Any],
    ) -> None:
        self.path = path
        self._mm = mm
        self._mv = memoryview(mm)
        self._data_offset = data_offset
        self._data_size = data_size
        self._manifest = manifest
        self._data_u8: torch.Tensor | None = None
        self._data_ptr = 0
        self._pinned = False
        self._closed = False
        self._lock_fd: int | None = None
        self._lock_stat: tuple[int, int, int, int] | None = None

        if data_size:
            region = self._mv[data_offset : data_offset + data_size]
            self._data_u8 = torch.frombuffer(region, dtype=torch.uint8)
            self._data_ptr = self._data_u8.data_ptr()
        self._pin()

    @classmethod
    def open(cls, path: str) -> SharedLoRAEntry:
        fd = os.open(path, os.O_RDONLY | _O_CLOEXEC)
        mm: mmap.mmap | None = None
        try:
            stat = os.fstat(fd)
            size = stat.st_size
            if size < _HEADER.size:
                raise SharedCacheError(f"Shared cache file is too small: {path}")
            if fcntl is not None:
                fcntl.flock(fd, fcntl.LOCK_SH)
                if os.name == "posix" and os.fstat(fd).st_nlink == 0:
                    raise SharedCacheError(f"Shared cache file was unlinked: {path}")
            mm = mmap.mmap(fd, size, access=mmap.ACCESS_COPY)
        except Exception:
            if mm is not None:
                mm.close()
            os.close(fd)
            raise

        try:
            (
                magic,
                version,
                header_size,
                data_offset,
                data_size,
                manifest_offset,
                manifest_len,
                _flags,
                _reserved,
            ) = _HEADER.unpack_from(mm, 0)
            if magic != _MAGIC:
                raise SharedCacheError(f"Bad shared cache magic in {path}")
            if version != _SCHEMA_VERSION:
                raise SharedCacheError(
                    f"Unsupported shared cache version {version} in {path}"
                )
            if header_size != _HEADER.size:
                raise SharedCacheError(f"Bad shared cache header size in {path}")
            if data_offset != _DATA_OFFSET:
                raise SharedCacheError(f"Bad shared cache data offset in {path}")
            if data_offset + data_size > size:
                raise SharedCacheError(f"Shared cache data is out of bounds: {path}")
            if manifest_offset + manifest_len > size:
                raise SharedCacheError(
                    f"Shared cache manifest is out of bounds: {path}"
                )
            raw_manifest = mm[manifest_offset : manifest_offset + manifest_len]
            manifest = json.loads(raw_manifest.decode("utf-8"))
            if not isinstance(manifest, dict):
                raise SharedCacheError(f"Invalid shared cache manifest: {path}")
            exclude_from_core_dump(mm)
            entry = cls(path, mm, int(data_offset), int(data_size), manifest)
        except Exception:
            mm.close()
            os.close(fd)
            raise

        if fcntl is not None:
            entry._lock_fd = fd
            entry._lock_stat = (
                int(stat.st_dev),
                int(stat.st_ino),
                int(stat.st_size),
                int(stat.st_mtime_ns),
            )
        else:
            os.close(fd)
        return entry

    def _pin(self) -> None:
        if self._data_u8 is None or not self._data_size:
            return
        if not is_pin_memory_available():
            return
        try:
            cudart = current_platform.cudart()
            result = cudart.cudaHostRegister(self._data_ptr, self._data_size, 0)
            if getattr(result, "value", result) == 0:
                self._pinned = True
            else:
                logger.warning_once(
                    "cudaHostRegister failed for shared LoRA cache %s (code=%s); "
                    "the shared tensors stay pageable and H2D copies may be slower.",
                    self.path,
                    getattr(result, "value", result),
                )
        except Exception as exc:  # pragma: no cover - platform specific
            logger.warning_once(
                "Could not pin shared LoRA cache %s; "
                "the shared tensors stay pageable and H2D copies may be slower: %s",
                self.path,
                exc,
            )

    def owns(self, tensor: torch.Tensor | None) -> bool:
        """Whether `tensor` is a view into this shared region."""
        if tensor is None or not self._data_size:
            return False
        ptr = tensor.data_ptr()
        return self._data_ptr <= ptr < self._data_ptr + self._data_size

    def _tensor(self, desc: dict[str, Any]) -> torch.Tensor:
        offset = int(desc["offset"])
        nbytes = int(desc["nbytes"])
        shape = tuple(int(x) for x in desc["shape"])
        dtype = _dtype_from_name(str(desc["dtype"]))
        if (
            offset < self._data_offset
            or nbytes < 0
            or offset + nbytes > self._data_offset + self._data_size
        ):
            raise SharedCacheError(f"Tensor is out of bounds in {self.path}")
        numel = 1
        for dim in shape:
            numel *= dim
        if nbytes != numel * dtype.itemsize:
            raise SharedCacheError(f"Tensor size mismatch in {self.path}")
        if nbytes == 0:
            return torch.empty(shape, dtype=dtype)
        tensor = torch.frombuffer(self._mv[offset : offset + nbytes], dtype=dtype)
        return tensor.view(shape)

    def _tensor_by_id(self, tensor_id: str) -> torch.Tensor:
        return self._tensor(self._manifest["tensors"][str(tensor_id)])

    def materialize(self, lora_model_id: int) -> LoRAModel:
        """Build fresh LoRA metadata over the shared tensor views."""
        loras: dict[str, LoRALayerWeights] = {}
        for item in self._manifest["loras"]:
            name = str(item["module_name"])
            rank = int(item["rank"])
            if item.get("kind") == "packed":
                lora_a = [
                    self._tensor_by_id(tensor_id) if tensor_id is not None else None
                    for tensor_id in item["lora_a"]
                ]
                lora_b = [
                    self._tensor_by_id(tensor_id) if tensor_id is not None else None
                    for tensor_id in item["lora_b"]
                ]
                loras[name] = PackedLoRALayerWeights(
                    name,
                    rank,
                    list(item["lora_alphas"]),
                    lora_a,
                    lora_b,
                    scaling=[
                        float(x) if x is not None else None for x in item["scaling"]
                    ],
                )
            else:
                lora_a = (
                    self._tensor_by_id(item["lora_a"])
                    if item.get("lora_a") is not None
                    else None
                )
                lora_b = (
                    self._tensor_by_id(item["lora_b"])
                    if item.get("lora_b") is not None
                    else None
                )
                loras[name] = LoRALayerWeights(
                    name,
                    rank,
                    item["lora_alpha"],
                    lora_a,
                    lora_b,
                    scaling=float(item.get("scaling", 1.0)),
                )

        modules_to_save: dict[str, LoRAFullModuleWeights] = {}
        for item in self._manifest.get("modules_to_save", []):
            name = str(item["module_name"])
            weight = (
                self._tensor_by_id(item["weight"])
                if item["weight"] is not None
                else None
            )
            bias = (
                self._tensor_by_id(item["bias"]) if item["bias"] is not None else None
            )
            modules_to_save[name] = LoRAFullModuleWeights(name, weight, bias)

        model = LoRAModel(
            lora_model_id,
            int(self._manifest["rank"]),
            loras,
            bool(self._manifest.get("is_3d_lora_weight", False)),
            modules_to_save=modules_to_save,
        )
        model._shared_cache_entry = self  # type: ignore[attr-defined]
        return model

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._pinned:
            try:
                cudart = current_platform.cudart()
                cudart.cudaHostUnregister(self._data_ptr)
            except Exception:  # pragma: no cover - platform specific
                logger.warning("Failed to unpin shared LoRA cache %s", self.path)
            self._pinned = False
        self._data_u8 = None
        with contextlib.suppress(Exception):
            self._mv.release()
        with contextlib.suppress(Exception):
            self._mm.close()

        if self._lock_fd is not None:
            fd = self._lock_fd
            self._lock_fd = None
            with contextlib.suppress(OSError):
                fcntl.flock(fd, fcntl.LOCK_UN)
            with contextlib.suppress(OSError):
                os.close(fd)
            with contextlib.suppress(Exception):
                self._unlink_if_unused()

    @staticmethod
    def _stat_key(stat: os.stat_result) -> tuple[int, int, int, int]:
        return (
            int(stat.st_dev),
            int(stat.st_ino),
            int(stat.st_size),
            int(stat.st_mtime_ns),
        )

    def _unlink_if_unused(self) -> None:
        if fcntl is None or self._lock_stat is None:
            return
        try:
            fd = os.open(self.path, os.O_RDONLY | _O_CLOEXEC)
        except OSError:
            return
        try:
            if self._stat_key(os.fstat(fd)) != self._lock_stat:
                return
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                return
            try:
                try:
                    current = self._stat_key(os.stat(self.path))
                except OSError:
                    return
                if current == self._lock_stat:
                    with contextlib.suppress(OSError):
                        os.unlink(self.path)
            finally:
                with contextlib.suppress(OSError):
                    fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            with contextlib.suppress(OSError):
                os.close(fd)

    def __del__(self) -> None:
        with contextlib.suppress(Exception):
            self.close()

    @staticmethod
    def _write_blob(
        mm: mmap.mmap,
        desc: dict[str, Any],
        tensor: torch.Tensor,
        scale: float,
    ) -> None:
        offset = int(desc["offset"])
        nbytes = int(tensor.nbytes)
        if not nbytes:
            return
        dst = torch.frombuffer(
            memoryview(mm)[offset : offset + nbytes],
            dtype=tensor.dtype,
        ).view(tensor.shape)
        dst.copy_(tensor)
        if scale != 1.0:
            dst.mul_(scale)

    @classmethod
    def write(cls, path: str, model: LoRAModel) -> None:
        manifest, blobs, data_size = cls._build_manifest(model)
        manifest_bytes = json.dumps(
            manifest,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
        ).encode("utf-8")
        manifest_offset = _DATA_OFFSET + data_size
        total_size = _align(manifest_offset + len(manifest_bytes), mmap.PAGESIZE)

        cache_dir = os.path.dirname(path)
        free_bytes = shutil.disk_usage(cache_dir).free
        if total_size > free_bytes:
            raise SharedCacheError(
                f"Not enough space in {cache_dir} for shared LoRA cache "
                f"({total_size} bytes needed, {free_bytes} bytes free)"
            )

        fd = os.open(
            path,
            os.O_RDWR | os.O_CREAT | os.O_EXCL | _O_CLOEXEC,
            0o600,
        )
        try:
            os.ftruncate(fd, total_size)
            mm = mmap.mmap(fd, total_size, access=mmap.ACCESS_WRITE)
            try:
                exclude_from_core_dump(mm)
                for tensor_id, tensor, scale in blobs:
                    cls._write_blob(mm, manifest["tensors"][tensor_id], tensor, scale)
                mm[manifest_offset : manifest_offset + len(manifest_bytes)] = (
                    manifest_bytes
                )
                header = _HEADER.pack(
                    _MAGIC,
                    _SCHEMA_VERSION,
                    _HEADER.size,
                    _DATA_OFFSET,
                    data_size,
                    manifest_offset,
                    len(manifest_bytes),
                    0,
                    0,
                )
                mm[0 : _HEADER.size] = header
                mm.flush()
            finally:
                mm.close()
            os.fsync(fd)
        finally:
            os.close(fd)

    @classmethod
    def _build_manifest(
        cls, model: LoRAModel
    ) -> tuple[dict[str, Any], list[tuple[str, torch.Tensor, float]], int]:
        tensors: dict[str, dict[str, Any]] = {}
        blobs: list[tuple[str, torch.Tensor, float]] = []

        def add_tensor(tensor: torch.Tensor | None, scale: float = 1.0) -> str | None:
            if tensor is None:
                return None
            tensor = tensor.detach()
            if tensor.device.type != "cpu":
                tensor = tensor.cpu()
            if not tensor.is_contiguous():
                tensor = tensor.contiguous()
            tensor_id = str(len(blobs))
            tensors[tensor_id] = {
                "shape": list(tensor.shape),
                "dtype": _dtype_name(tensor.dtype),
                "nbytes": int(tensor.nbytes),
            }
            blobs.append((tensor_id, tensor, float(scale)))
            return tensor_id

        loras: list[dict[str, Any]] = []
        for name, lora in model.loras.items():
            if isinstance(lora, PackedLoRALayerWeights):
                lora_a = [add_tensor(x) for x in lora.lora_a]
                lora_b: list[str | None] = []
                scaling: list[float | None] = []
                for tensor, layer_scale in zip(lora.lora_b, lora.scaling):
                    if tensor is None or layer_scale is None:
                        lora_b.append(None)
                        scaling.append(None)
                        continue
                    lora_b.append(add_tensor(tensor, float(layer_scale)))
                    scaling.append(1.0)
                loras.append(
                    {
                        "kind": "packed",
                        "module_name": name,
                        "rank": int(lora.rank),
                        "lora_alphas": list(lora.lora_alphas),
                        "scaling": scaling,
                        "lora_a": lora_a,
                        "lora_b": lora_b,
                    }
                )
            else:
                lora_a = add_tensor(lora.lora_a)
                lora_b = add_tensor(lora.lora_b, float(lora.scaling))
                loras.append(
                    {
                        "kind": "layer",
                        "module_name": name,
                        "rank": int(lora.rank),
                        "lora_alpha": lora.lora_alpha,
                        "scaling": 1.0,
                        "lora_a": lora_a,
                        "lora_b": lora_b,
                    }
                )

        modules_to_save: list[dict[str, Any]] = []
        for name, full_module in model.modules_to_save.items():
            modules_to_save.append(
                {
                    "module_name": name,
                    "weight": add_tensor(full_module.weight),
                    "bias": add_tensor(full_module.bias),
                }
            )

        offset = _DATA_OFFSET
        for tensor_id, tensor, _scale in blobs:
            offset = _align(offset, _TENSOR_ALIGN)
            tensors[tensor_id]["offset"] = offset
            offset += int(tensor.nbytes)
        data_size = offset - _DATA_OFFSET

        manifest = {
            "version": _SCHEMA_VERSION,
            "rank": int(model.rank),
            "is_3d_lora_weight": bool(model.is_3d_lora_weight),
            "loras": loras,
            "modules_to_save": modules_to_save,
            "tensors": tensors,
        }
        return manifest, blobs, data_size


class SharedLoRACache:
    """Process-local handle to the host shared LoRA cache."""

    def __init__(self, lora_config: LoRAConfig) -> None:
        self._config = lora_config
        self.enabled = bool(getattr(lora_config, "enable_shared_cache", False))
        self.cache_dir: str | None = None
        self._entries: weakref.WeakValueDictionary[str, SharedLoRAEntry] = (
            weakref.WeakValueDictionary()
        )
        self._lock = threading.RLock()
        try:
            self._wait_seconds = float(
                os.environ.get(
                    "VLLM_LORA_SHARED_CACHE_WAIT_SECONDS",
                    str(_DEFAULT_WAIT_SECONDS),
                )
            )
        except ValueError:
            self._wait_seconds = _DEFAULT_WAIT_SECONDS

        if not self.enabled:
            return

        configured = getattr(lora_config, "shared_cache_dir", None)
        self.cache_dir = (
            os.path.abspath(os.path.expanduser(configured))
            if configured
            else _default_cache_dir()
        )
        try:
            os.makedirs(self.cache_dir, mode=0o700, exist_ok=True)
            os.chmod(self.cache_dir, 0o700)
        except OSError as exc:
            logger.warning(
                "Disabling shared LoRA cache: cannot create %s: %s",
                self.cache_dir,
                exc,
            )
            self.enabled = False
            self.cache_dir = None
            return

        with contextlib.suppress(Exception):
            self._sweep_stale_entries()

    @property
    def supports(self) -> bool:
        return self.enabled and self.cache_dir is not None

    def _sweep_stale_entries(self) -> None:
        """Remove cache files no running process is currently locking."""
        if fcntl is None or self.cache_dir is None:
            return

        now = time.time()
        removed = 0
        try:
            names = os.listdir(self.cache_dir)
        except OSError:
            return

        for name in names:
            path = os.path.join(self.cache_dir, name)
            if name.startswith("lora-") and name.endswith(".tmp"):
                try:
                    if now - os.stat(path).st_mtime < _STALE_TMP_GRACE_SECONDS:
                        continue
                    os.unlink(path)
                    removed += 1
                except OSError:
                    continue
                continue

            if not (name.startswith("lora-") and name.endswith(".mmap")):
                continue

            try:
                initial = os.stat(path)
                if now - initial.st_mtime < _STALE_ENTRY_GRACE_SECONDS:
                    continue
                stat_key = SharedLoRAEntry._stat_key(initial)
                fd = os.open(path, os.O_RDONLY | _O_CLOEXEC)
            except OSError:
                continue

            try:
                try:
                    if SharedLoRAEntry._stat_key(os.fstat(fd)) != stat_key:
                        continue
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except OSError:
                    continue

                try:
                    try:
                        current = SharedLoRAEntry._stat_key(os.stat(path))
                    except OSError:
                        continue
                    if current != stat_key:
                        continue
                    with contextlib.suppress(OSError):
                        os.unlink(path)
                        removed += 1
                finally:
                    with contextlib.suppress(OSError):
                        fcntl.flock(fd, fcntl.LOCK_UN)
            finally:
                with contextlib.suppress(OSError):
                    os.close(fd)

        if removed:
            logger.info_once(
                "Removed %d stale shared LoRA cache file(s) from %s",
                removed,
                self.cache_dir,
            )

    def build_key(
        self,
        *,
        lora_path: str,
        lora_config: LoRAConfig,
        model_identity: dict[str, Any],
        model_class: str,
        expected_lora_modules: set[str],
        skip_prefixes: list[str] | None,
        unsupported_lora_modules: set[str] | None,
        moe_ep_spec: Any | None,
        vocab_size: int,
        is_3d_lora_weight: bool,
    ) -> str | None:
        if not self.supports:
            return None
        weight_file = _select_weight_file(lora_path)
        config_file = os.path.join(lora_path, "adapter_config.json")
        if weight_file is None or not os.path.isfile(config_file):
            return None
        try:
            with open(config_file, "rb") as f:
                config_sha = hashlib.sha256(f.read()).hexdigest()
            ep_spec = None
            if moe_ep_spec is not None:
                ep_spec = [
                    int(moe_ep_spec.ep_rank),
                    int(moe_ep_spec.local_num_experts),
                    int(moe_ep_spec.global_num_experts),
                ]
            material = {
                "schema": _SCHEMA_VERSION,
                "adapter": os.path.realpath(lora_path),
                "weights": [
                    os.path.realpath(weight_file),
                    _stat_signature(weight_file),
                ],
                "adapter_config_sha256": config_sha,
                "model": model_identity,
                "model_class": model_class,
                "vocab_size": int(vocab_size),
                "lora": {
                    "dtype": str(getattr(lora_config, "lora_dtype", None)),
                    "max_rank": int(getattr(lora_config, "max_lora_rank", 0)),
                    "target_modules": sorted(
                        getattr(lora_config, "target_modules", None) or []
                    ),
                    "fully_sharded": bool(
                        getattr(lora_config, "fully_sharded_loras", False)
                    ),
                    "tower_connector": bool(
                        getattr(lora_config, "enable_tower_connector_lora", False)
                    ),
                    "mixed_moe": bool(
                        getattr(lora_config, "enable_mixed_moe_lora_format", False)
                    ),
                    "moe_shared": bool(
                        getattr(lora_config, "enable_moe_shared_loras", False)
                    ),
                    "max_cls_labels": getattr(lora_config, "max_lora_cls_labels", None),
                },
                "expected_modules": sorted(expected_lora_modules),
                "skip_prefixes": sorted(skip_prefixes or []),
                "unsupported_modules": sorted(unsupported_lora_modules or []),
                "ep_spec": ep_spec,
                "is_3d_lora_weight": bool(is_3d_lora_weight),
            }
        except OSError:
            return None
        payload = json.dumps(
            material, sort_keys=True, separators=(",", ":"), ensure_ascii=True
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def _path(self, key: str) -> str:
        assert self.cache_dir is not None
        return os.path.join(self.cache_dir, f"lora-{key}.mmap")

    def _get_cached(self, key: str) -> SharedLoRAEntry | None:
        with self._lock:
            return self._entries.get(key)

    def _remember(self, key: str, entry: SharedLoRAEntry) -> None:
        with self._lock:
            self._entries[key] = entry

    def _open(self, path: str) -> SharedLoRAEntry | None:
        try:
            return SharedLoRAEntry.open(path)
        except Exception as exc:
            logger.warning_once("Could not open shared LoRA cache %s: %s", path, exc)
            return None

    def _discard(self, path: str) -> None:
        with contextlib.suppress(OSError):
            os.unlink(path)

    def _materialize(
        self,
        key: str,
        path: str,
        entry: SharedLoRAEntry,
        lora_model_id: int,
    ) -> LoRAModel | None:
        try:
            return entry.materialize(lora_model_id)
        except Exception as exc:
            logger.warning_once(
                "Could not read shared LoRA cache %s; reloading privately: %s",
                path,
                exc,
            )
            with self._lock:
                self._entries.pop(key, None)
            self._discard(path)
            return None

    def get_or_load(
        self,
        key: str,
        lora_model_id: int,
        loader: Callable[[], LoRAModel],
    ) -> LoRAModel | None:
        """Return an adapter backed by the shared cache, or `None` to load.

        `loader` is called by at most one process for a given key. If the
        loader itself raises, the exception is propagated unchanged.
        """
        if not self.supports:
            return None

        entry = self._get_cached(key)
        if entry is not None:
            return self._materialize(key, self._path(key), entry, lora_model_id)

        path = self._path(key)
        if os.path.exists(path):
            entry = self._open(path)
            if entry is not None:
                self._remember(key, entry)
                return self._materialize(key, path, entry, lora_model_id)
            self._discard(path)

        lock = _KeyLock(f"{path}.lock")
        if not lock.acquire():
            entry = self._wait_for_entry(path)
            if entry is not None:
                self._remember(key, entry)
                return self._materialize(key, path, entry, lora_model_id)
            return None

        try:
            if os.path.exists(path):
                entry = self._open(path)
                if entry is not None:
                    self._remember(key, entry)
                    return self._materialize(key, path, entry, lora_model_id)
                self._discard(path)

            model = loader()
            tmp_path = f"{path}.{os.getpid()}.{uuid.uuid4().hex}.tmp"
            try:
                SharedLoRAEntry.write(tmp_path, model)
                os.replace(tmp_path, path)
            except Exception as exc:
                logger.warning_once(
                    "Could not publish shared LoRA cache %s: %s", path, exc
                )
                self._discard(tmp_path)
                return model

            entry = self._open(path)
            if entry is None:
                self._discard(path)
                return model
            self._remember(key, entry)
            return self._materialize(key, path, entry, lora_model_id) or model
        finally:
            lock.release()

    def _wait_for_entry(self, path: str) -> SharedLoRAEntry | None:
        deadline = time.monotonic() + self._wait_seconds
        while time.monotonic() < deadline:
            if os.path.exists(path):
                entry = self._open(path)
                if entry is not None:
                    return entry
                self._discard(path)
                return None
            time.sleep(_POLL_INTERVAL_SECONDS)
        return None
