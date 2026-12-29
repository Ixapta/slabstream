"""Offline regression tests for mixed Comfy weights and raw slab transfers."""

from collections import Counter
from contextlib import nullcontext
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from comfyui_nodes import slabstream_nodes as nodes
from slabstream import slabstream_runtime as runtime
from test_comfyui_native_and_ram_guard import SLAB, ComfyPatcher, Model, Tensor, config


class Weight(runtime.SlabTensor):
    """Expose torch dtype names while storing BF16 bits in NumPy."""

    @property
    def dtype(self):
        return f"torch.{self.slab_dtype}"


def weight(dtype):
    raw = np.arange(4, dtype="u2" if dtype == "bfloat16" else "f4")
    return Weight(raw, dtype, raw.shape)


class MixedBlock:
    named_buffers = {}.items

    def __init__(self):
        def layer(dtype):
            return SimpleNamespace(weight=weight(dtype), comfy_cast_weights=False)

        self.proj = [layer("bfloat16") for _ in range(256)]
        self.proj[0].bias = weight("float32")
        self.proj[1].weight_function = [id]
        self.proj[2].bias_function = [id]
        self.first = layer("float32")
        self.mod = SimpleNamespace(lin=layer("float32"))
        self.qknorm, self.prenorm, self.postnorm = [layer("float32") for _ in range(3)]
        self.norms = [layer("float32") for _ in range(168)]

    def layers(self):
        yield "first", self.first
        yield "mod.lin", self.mod.lin
        for name in ("qknorm", "prenorm", "postnorm"):
            yield name, getattr(self, name)
        for group in ("norms", "proj"):
            for index, layer in enumerate(getattr(self, group)):
                yield f"{group}.{index}", layer

    def named_parameters(self):
        for name, layer in self.layers():
            yield f"{name}.weight", layer.weight
        yield "proj.0.bias", self.proj[0].bias


class MixedModel:
    def __init__(self):
        self.blocks = [MixedBlock()]

    def modules(self):
        return [layer for _, layer in self.blocks[0].layers()]

    def named_parameters(self):
        for name, tensor in self.blocks[0].named_parameters():
            yield f"blocks.0.{name}", tensor


@pytest.mark.parametrize("source", ["get_dtype", "manual_cast_dtype", "dominant"])
def test_krea_casts_only_suppressed_for_matching_unpatched_layers(source):
    owner = SimpleNamespace(diffusion_model=MixedModel(), get_dtype=Mock(return_value=None))
    if source == "manual_cast_dtype":
        owner.manual_cast_dtype = "torch.bfloat16"
        owner.get_dtype.return_value = "torch.float32"
    elif source == "get_dtype":
        owner.get_dtype.return_value = "torch.bfloat16"
    patched, = nodes.SlabStreamModelPatcher().patch_model(ComfyPatcher(owner))
    root, session = patched.model.diffusion_model, patched.slabstream_session
    assert Counter(t.dtype for _, t in root.named_parameters()) == {
        "torch.bfloat16": 256, "torch.float32": 174}
    patched.load("cpu")
    assert owner.get_dtype.call_count == (source != "manual_cast_dtype")
    block = root.blocks[0]
    assert all(layer.comfy_cast_weights is True for layer in (
        block.first, block.mod.lin, block.qknorm, block.prenorm, block.postnorm,
        *block.norms, *block.proj[:3]))
    assert all(layer.comfy_cast_weights is False for layer in block.proj[3:])
    assert len(session._saved_cast_weights) == 253
    patched.unpatch_model()
    assert all(layer.comfy_cast_weights is True for layer in root.modules())
    assert not session._saved_cast_weights


def test_reload_honors_owner_dtype_even_when_all_weights_are_fp32():
    owner = SimpleNamespace(diffusion_model=Model())
    patched, = nodes.SlabStreamModelPatcher().patch_model(ComfyPatcher(owner), config())
    layers = patched.model.diffusion_model.modules()
    patched.load("cpu")
    assert all(layer.comfy_cast_weights is False for layer in layers)
    patched.model.get_dtype = lambda: "torch.bfloat16"
    patched.load("cpu")
    assert all(layer.comfy_cast_weights is True for layer in layers)
    assert not patched.slabstream_session._saved_cast_weights
    patched.unpatch_model()


def test_cast_suppression_requires_a_known_dtype_and_a_tensor():
    layer = SimpleNamespace(weight=None, bias=weight("bfloat16"))
    assert nodes._module_dtypes_match(layer, "bfloat16")
    assert not nodes._module_dtypes_match(layer, None)
    layer.bias = None
    assert not nodes._module_dtypes_match(layer, "bfloat16")


def test_raw_views_preserve_byte_order_and_borrow_contiguous_slices():
    data = np.arange(30, dtype="u2").reshape(5, 6)
    for src in (data[1:], data.T, data[:, ::-1]):
        view = runtime._raw_view(src)
        assert view.tobytes() == src.tobytes() and view.flags.c_contiguous
        assert np.shares_memory(view, src) == src.flags.c_contiguous


@pytest.mark.parametrize("strategy", ["interleaved_raw", "micro_slab_split", "stream_all"])
def test_raw_slabs_borrow_the_original_weights(strategy, monkeypatch):
    pack = Mock(side_effect=AssertionError("packing a raw slab"))
    monkeypatch.setattr(runtime, "pack_mixed_block_layout", pack)
    model, reference = Model(), Model()
    originals = dict(model.named_parameters())
    cfg = replace(config(1.5), residency=strategy)
    handle = runtime.SlabStreamHandle(model, cfg)
    stats = handle.stats
    assert 0 < stats.host_pinned_bytes <= int(cfg.host_pin_budget_gb * 2**30) < stats.streamed_bytes
    if strategy == "interleaved_raw":
        assert stats.resident_bytes == SLAB and stats.host_pinned_bytes == SLAB
    # The simulated arena leaves even the slabs within the pin budget as views.
    assert len(handle._streamed) > 2
    for _, bindings, slab, encoded in handle._streamed:
        assert not encoded and isinstance(slab, runtime._ZeroCopySlab)
        assert not slab.is_pinned() and slab.staging_alloc_bytes == 0
        for binding, (_, length, view) in zip(bindings, slab.slices, strict=True):
            assert view.ctypes.data == binding.original.ctypes.data
            assert view.dtype == np.uint8 and view.shape == (length,)
            assert length == binding.original.nbytes
    for step in range(3):
        assert model(step).tobytes() == reference(step).tobytes()
    handle.close()
    assert not model.hooks and dict(model.named_parameters()) == originals
    pack.assert_not_called()


class Buffer(Tensor):
    def __getitem__(self, key):
        return Buffer(self.data[key], self.pinned)

    def pin_memory(self):
        return Buffer(self.data.copy(), 1)

    def data_ptr(self):
        return self.data.ctypes.data


@pytest.mark.parametrize("backend", [runtime._TorchArena, runtime._NativeArena])
def test_bounce_waits_only_before_overwriting_a_busy_slot(backend):
    arena = object.__new__(backend)
    allocations, waits, sent = [], [], []
    left, right = np.array([1, 2, 3], "u1"), np.array([4, 5], "u1")
    slab = runtime._ZeroCopySlab(8, ((0, 3, left), (6, 2, right)))
    expected = bytes([1, 2, 3, 0, 0, 0, 4, 5])

    def empty(size, dtype):
        allocations.append(size)
        return Buffer(np.zeros(size, dtype))

    def from_numpy(array):
        assert array is left or array is right
        return Buffer(array)

    def settle(slot):
        waits.append((slot, arena._bounce[slot].data.tobytes()))

    def upload(handle, slot, ptr, size):
        sent.append((slot, ptr.value, size.value))
        return 0

    arena.torch = SimpleNamespace(empty=empty, uint8=np.uint8, from_numpy=from_numpy)
    arena.depth, arena.slot_bytes = 2, 8
    arena.memory = Buffer(np.zeros(16, "u1"))
    arena.cuda = SimpleNamespace(stream=nullcontext, synchronize=lambda: None)
    arena.stream = SimpleNamespace(wait_event=id, record_event=id)
    arena.done, arena.filled = [0, 1], [0, 1]
    arena.handle, arena._settle = None, settle
    arena.engine = SimpleNamespace(library=SimpleNamespace(ixs_cuda_async_h2d_raw=upload))

    assert arena.stage_unpinned(slab) is slab
    arena.place(8, slab)
    assert not allocations and arena.memory.data[8:].tobytes() == expected
    pinned = arena.pin(slab)
    assert pinned.is_pinned() and pinned.data.tobytes() == expected
    arena.upload(0, pinned, False)
    assert arena._bounce is None and allocations == [8]
    for slot in (0, 1):
        arena.upload(slot, slab, False)
        assert arena._bounce[slot].data.tobytes() == expected
    assert not waits and arena._bounce_busy == [True, True]
    left[0] = 9
    arena.upload(1, slab, False)
    assert waits == [(1, expected)]
    assert arena._bounce[1].data[0] == 9
    if backend is runtime._NativeArena:
        first, second = arena._bounce
        assert sent == [(0, pinned.data_ptr(), 8), (0, first.data_ptr(), 8),
                        (1, second.data_ptr(), 8), (1, second.data_ptr(), 8)]
    else:
        assert arena.memory.data[8] == 9
    arena.synchronize()
    arena.upload(0, slab, False)
    assert waits == [(1, expected)] and allocations == [8, 8, 8]
    assert sum(buf.nbytes for buf in arena._bounce) == arena.depth * arena.slot_bytes
