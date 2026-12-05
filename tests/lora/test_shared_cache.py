# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import gc
import multiprocessing as mp
import os
import sys
import time

import pytest
import torch

from vllm.config.lora import LoRAConfig
from vllm.lora.lora_model import LoRAModel
from vllm.lora.lora_weights import LoRALayerWeights, PackedLoRALayerWeights
from vllm.lora.shared_cache import SharedLoRACache


def _make_adapter(lora_id: int = 1) -> LoRAModel:
    lora_a = torch.arange(32, dtype=torch.float32).reshape(4, 8)
    lora_b = torch.arange(32, dtype=torch.float32).reshape(8, 4)
    return LoRAModel(
        lora_id,
        4,
        {
            "q_proj": LoRALayerWeights(
                "q_proj",
                4,
                8,
                lora_a,
                lora_b,
                scaling=2.0,
            )
        },
    )


def _cache(tmp_path) -> SharedLoRACache:
    return SharedLoRACache(
        LoRAConfig(
            enable_shared_cache=True,
            shared_cache_dir=str(tmp_path / "cache"),
        )
    )


def test_shared_cache_roundtrip_and_scaling(tmp_path):
    cache = _cache(tmp_path)
    assert cache.supports
    calls = 0

    def loader() -> LoRAModel:
        nonlocal calls
        calls += 1
        return _make_adapter(7)

    first = cache.get_or_load("key", 7, loader)
    second = cache.get_or_load("key", 7, loader)

    assert calls == 1
    assert first is not None and second is not None

    expected_b = torch.arange(32, dtype=torch.float32).reshape(8, 4) * 2.0
    assert torch.equal(first.loras["q_proj"].lora_b, expected_b)
    assert first.loras["q_proj"].scaling == 1.0

    # Fresh metadata per materialization, shared physical storage.
    assert first.loras["q_proj"] is not second.loras["q_proj"]
    assert (
        first.loras["q_proj"].lora_a.data_ptr()
        == second.loras["q_proj"].lora_a.data_ptr()
    )

    entry = first._shared_cache_entry
    assert entry.owns(first.loras["q_proj"].lora_a)
    assert not entry.owns(torch.zeros(1))

    # Scaling was folded into lora_b during publication, so optimize is a no-op.
    before = first.loras["q_proj"].lora_b.clone()
    first.loras["q_proj"].optimize()
    assert torch.equal(before, first.loras["q_proj"].lora_b)


@pytest.mark.skipif(
    not sys.platform.startswith("linux"),
    reason="reference-counted cache cleanup uses POSIX flock",
)
def test_shared_cache_file_is_removed_after_last_reference(tmp_path):
    cache = _cache(tmp_path)
    path = cache._path("cleanup")
    model = cache.get_or_load("cleanup", 1, lambda: _make_adapter(1))
    assert model is not None
    assert os.path.exists(path)

    del model
    gc.collect()
    assert not os.path.exists(path)


@pytest.mark.skipif(
    not sys.platform.startswith("linux"),
    reason="startup sweeping uses POSIX flock",
)
def test_startup_sweep_removes_only_unused_files(tmp_path):
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    stale = cache_dir / "lora-stale.mmap"
    fresh = cache_dir / "lora-fresh.mmap"
    stale_tmp = cache_dir / "lora-stale.mmap.123.abc.tmp"
    stale.write_bytes(b"stale")
    fresh.write_bytes(b"fresh")
    stale_tmp.write_bytes(b"stale-tmp")
    old = time.time() - 7200
    os.utime(stale, (old, old))
    os.utime(stale_tmp, (old, old))

    first = _cache(tmp_path)
    assert not stale.exists()
    assert not stale_tmp.exists()
    assert fresh.exists()

    model = first.get_or_load("active", 1, lambda: _make_adapter(1))
    assert model is not None
    active_path = first._path("active")
    assert os.path.exists(active_path)
    os.utime(active_path, (old, old))

    # A second startup must not delete a file another process/worker has open.
    _cache(tmp_path)
    assert os.path.exists(active_path)


def test_shared_cache_packed_layer_roundtrip(tmp_path):
    cache = _cache(tmp_path)
    lora_a = torch.arange(32, dtype=torch.float32).reshape(4, 8)
    lora_b = torch.arange(32, dtype=torch.float32).reshape(8, 4)
    packed = PackedLoRALayerWeights(
        "qkv_proj",
        4,
        [8, None],
        [lora_a, None],
        [lora_b, None],
        scaling=[2.0, None],
    )
    adapter = LoRAModel(1, 4, {"qkv_proj": packed})

    result = cache.get_or_load("packed", 1, lambda: adapter)
    assert result is not None
    loaded = result.loras["qkv_proj"]
    assert isinstance(loaded, PackedLoRALayerWeights)
    assert torch.equal(loaded.lora_a[0], lora_a)
    assert torch.equal(loaded.lora_b[0], lora_b * 2.0)
    assert loaded.lora_a[1] is None
    assert loaded.lora_b[1] is None
    assert loaded.scaling == [1.0, None]


def test_corrupt_shared_cache_falls_back_and_republishes(tmp_path):
    cache = _cache(tmp_path)
    path = cache._path("key")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(b"not a cache")

    calls = 0

    def loader() -> LoRAModel:
        nonlocal calls
        calls += 1
        return _make_adapter(3)

    first = cache.get_or_load("key", 3, loader)
    assert first is not None
    assert calls == 1

    second = cache.get_or_load("key", 3, loader)
    assert second is not None
    assert calls == 1
    assert torch.equal(
        first.loras["q_proj"].lora_a,
        second.loras["q_proj"].lora_a,
    )


def test_shared_cache_key_tracks_adapter_file(tmp_path):
    adapter_dir = tmp_path / "adapter"
    adapter_dir.mkdir()
    weights = adapter_dir / "adapter_model.safetensors"
    weights.write_bytes(b"weights")
    (adapter_dir / "adapter_config.json").write_text("{}", encoding="utf-8")

    cache = _cache(tmp_path)
    kwargs = {
        "lora_path": str(adapter_dir),
        "lora_config": cache._config,
        "model_identity": {"model": "test-model", "revision": None},
        "model_class": "TestModel",
        "expected_lora_modules": {"q_proj"},
        "skip_prefixes": None,
        "unsupported_lora_modules": None,
        "moe_ep_spec": None,
        "vocab_size": 128,
        "is_3d_lora_weight": False,
    }
    first = cache.build_key(**kwargs)
    assert first is not None

    weights.write_bytes(b"different weights")
    second = cache.build_key(**kwargs)
    assert second is not None
    assert second != first


def _cache_process(
    cache_dir: str,
    key: str,
    leader: bool,
    started,
    release,
    loader_calls,
    results,
) -> None:
    cache = SharedLoRACache(
        LoRAConfig(
            enable_shared_cache=True,
            shared_cache_dir=cache_dir,
        )
    )

    def loader() -> LoRAModel:
        with loader_calls.get_lock():
            loader_calls.value += 1
        started.set()
        if leader and not release.wait(timeout=60):
            raise RuntimeError("timed out waiting to publish the adapter")
        return _make_adapter(1)

    model = cache.get_or_load(key, 1, loader)
    assert model is not None
    results.put((key, float(model.loras["q_proj"].lora_a.sum())))


def test_shared_cache_loads_once_across_processes(tmp_path):
    ctx = mp.get_context("spawn")
    key = "multiprocess-key"
    started = ctx.Event()
    release = ctx.Event()
    loader_calls = ctx.Value("i", 0)
    results = ctx.Queue()

    leader = ctx.Process(
        target=_cache_process,
        args=(
            str(tmp_path / "cache"),
            key,
            True,
            started,
            release,
            loader_calls,
            results,
        ),
    )
    follower = ctx.Process(
        target=_cache_process,
        args=(
            str(tmp_path / "cache"),
            key,
            False,
            started,
            release,
            loader_calls,
            results,
        ),
    )

    leader.start()
    assert started.wait(timeout=60), "leader did not start loading"
    follower.start()
    release.set()

    try:
        outputs = [results.get(timeout=60) for _ in range(2)]
    finally:
        leader.join(timeout=60)
        follower.join(timeout=60)

    assert loader_calls.value == 1
    assert leader.exitcode == 0
    assert follower.exitcode == 0
    assert {name for name, _ in outputs} == {key}
    assert all(value == pytest.approx(496.0) for _, value in outputs)
