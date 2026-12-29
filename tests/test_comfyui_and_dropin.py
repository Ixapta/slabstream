"""Streamed forwards must match plain ones bit for bit, and detaching must leave no trace."""

import sys
from functools import partialmethod
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import comfyui_nodes
import slabstream as ixi
from slabstream.mixed_dtype_slab import SlabTensor

NODES = comfyui_nodes.NODE_CLASS_MAPPINGS
CONFIG, PATCHER = NODES["SlabStreamVRAMConfig"], NODES["SlabStreamModelPatcher"]


def plan(width=1024):
    budget = 100 * width / 2**30
    return {"vram_budget_gb": budget, "activation_reserve_gb": budget / 100}


class Module:
    def __init__(self, params, buffers=(), **children):
        self.params, self.buffers, self.children = params, dict(buffers), children
        vars(self).update(children)

    def named(self, kind):
        yield from getattr(self, kind).items()
        for path, child in self.children.items():
            yield from ((f"{path}.{name}", tensor) for name, tensor in child.named(kind))

    named_parameters = partialmethod(named, "params")
    named_buffers = partialmethod(named, "buffers")


class Block(Module):
    def __init__(self, noise, hooks, seen):
        bf16 = (noise("f4").view("u4") >> 16).astype("u2")
        super().__init__(
            {}, {"scale": np.full(bf16.shape, noise("f4")[0])},
            attn=Module({"weight": noise("f2"), "lora_A": noise("f4")}),
            mlp=Module({"weight": SlabTensor(bf16, "bfloat16", bf16.shape), "bias": noise("i1")}))
        self.hooks, self.seen = hooks, seen

    def register_forward_pre_hook(self, function, after=0):
        hook = self, after, function
        self.hooks.append(hook)
        return SimpleNamespace(remove=lambda: self.hooks.remove(hook))

    register_forward_hook = partialmethod(register_forward_pre_hook, after=1)

    def fire(self, moment, *arguments):
        for block, after, function in tuple(self.hooks):
            if block is self and after == moment:
                function(self, *arguments)

    def __call__(self, x):
        self.fire(0, (x,))
        scale, weight, lora, bf16, bias = used = arrays(self, "buffers", "params").values()
        self.seen.append([array.ctypes.data for array in used])
        if np.isnan(x[0]):
            raise FloatingPointError
        x = np.add.accumulate(x * weight.astype("f4") + lora * scale) / 64
        x = x * (bf16.astype("u4") << 16).view("f4") + bias
        self.fire(1, (x,), x)
        return x


class Model(Module):
    def __init__(self, *depths, width=1024):
        rng = np.random.default_rng(7)

        def noise(dtype):
            return (rng.normal(size=width) * 3).astype(dtype)
        super().__init__({"stem": noise("f8")}, {"steps": np.arange(width)})
        self.registered_hooks, self.seen = [], []
        for stage, depth in enumerate(depths):
            blocks = [Block(noise, self.registered_hooks, self.seen) for _ in range(depth)]
            setattr(self, f"stage_{stage}", blocks)
            self.children |= {f"stage_{stage}.{at}": block for at, block in enumerate(blocks)}

    def __call__(self, step):
        x = (self.params["stem"] * (self.buffers["steps"] + step)).astype("f4")
        for block in self.children.values():
            x = block(x)
        return x


def arrays(module, *kinds):
    return {name: getattr(tensor, "raw", tensor)
            for kind in kinds for name, tensor in module.named(kind)}


def snapshot(model):
    tensors = arrays(model, "params", "buffers")
    return {name: (id(array), array.tobytes()) for name, array in tensors.items()}


def assert_streams_exactly(streamed, reference):
    for step in range(3):
        out, ref = streamed(step), reference(step)
        assert np.isfinite(ref).all() and ref.any()
        assert np.array_equal(out.view(np.uint32), ref.view(np.uint32))


@pytest.fixture(scope="module")
def engine(tmp_path_factory):
    return ixi.load_v5_engine(ixi.build_v5_host_library(tmp_path_factory.mktemp("v5"), 0))


@pytest.mark.parametrize("depths", [(9,), (5, 6)])
@pytest.mark.parametrize("options", [
    {}, {"lora_policy": "copacked", "ring_depth": 2}, {"residency": "stream_all"},
    {"residency": "micro_slab_split"}, {"residency": "selective_ixsb_v3", "ring_depth": 2},
], ids=str)
def test_streams_bit_exactly_and_detaches_cleanly(depths, options, engine):
    encodes = "selective_ixsb_v3" in options.values()
    width = 2**14 if encodes else 2**10
    model, reference = Model(*depths, width=width), Model(*depths, width=width)
    before = snapshot(model)
    handle = ixi.apply_slabstream_offload(
        model, **plan(width), **options, lib=engine if encodes else None)
    stats, memory = handle.stats, handle._arena.memory
    assert len(model.registered_hooks) == 2 * stats.streamed_blocks > 2 * handle.config.ring_depth
    assert handle.state is ixi.LifecycleState.ATTACHED
    assert_streams_exactly(model, reference)
    assert handle.state is ixi.LifecycleState.PRIMED

    assert stats.ring_allocations == 1 and stats.frag_delta_bytes == 0
    assert memory.nbytes < stats.peak_vram_bytes <= int(handle.config.vram_budget_gb * 1024**3)
    assert (stats.uploaded_bytes < 3 * stats.streamed_bytes) == encodes
    # Blocks read every tensor from the arena, at the same offsets in each step.
    seen = np.array(model.seen).reshape(3, sum(depths), 5) - memory.ctypes.data
    assert (seen >= 0).all() and (seen < memory.nbytes).all() and (seen == seen[0]).all()

    for target in (model, handle, model):
        assert ixi.remove_slabstream_offload(target) is handle.close() is ixi.LifecycleState.CLOSED
        assert not model.registered_hooks and snapshot(model) == before
    assert vars(model).keys() == vars(reference).keys()


def test_failed_forward_and_resident_model():
    model, reference = Model(9), Model(9)
    before = snapshot(model)
    first = ixi.apply_slabstream_offload(model, **plan())
    with pytest.raises(FloatingPointError):
        model(np.nan)
    assert_streams_exactly(model, reference)
    second = ixi.apply_slabstream_offload(model)  # everything fits
    assert first.state is ixi.LifecycleState.CLOSED
    assert second.stats.streamed_blocks == len(model.registered_hooks) == 0
    assert_streams_exactly(model, reference)
    ixi.remove_slabstream_offload(model)
    assert snapshot(model) == before


@pytest.mark.parametrize("options", [
    {"vram_budget_gb": 0}, {"vram_budget_gb": float("nan")}, {"activation_reserve_gb": 1},
    {"ring_depth": 1}, {"ring_depth": 9}, {"residency": "none"}, plan(50),
    {"backend": "cuda_native"}, {"residency": "selective_ixsb_v3"}, {"pcie_bw_gbps": 0},
], ids=str)
def test_refusals_leave_the_model_alone(options):
    model = Model(9)
    before = snapshot(model)
    with pytest.raises(ValueError):
        ixi.apply_slabstream_offload(model, **plan() | options)
    assert snapshot(model) == before and not model.registered_hooks


def test_select_compression_mode():
    modes = [ixi.select_compression_mode(x, resident_fraction=0.5) for x in (12.3, 8, 7.99, 3)]
    assert modes == ["interleaved_raw"] * 2 + ["selective_ixsb_v3"] * 2
    with pytest.raises(ixi.SlabStreamError):
        ixi.select_compression_mode(8, resident_fraction=1.5)


class Patcher:  # shares its model with its clones, as in ComfyUI
    def __init__(self, model, callbacks=()):
        self.model, self.callbacks, self.calls = model, [*callbacks], []

    def clone(self):
        clone = type(self)(self.model, self.callbacks)
        for *_, callback in self.callbacks:
            callback(self, clone)
        return clone

    def unpatch_model(self, **options):
        self.calls.append(options)


class LoadingPatcher(Patcher):
    backup = {}

    def load(self, device, lowvram_model_memory=0, force_patch_weights=False, full_load=False):
        self.calls.append((lowvram_model_memory, full_load))


class CallbackPatcher(LoadingPatcher):
    def add_callback_with_key(self, *entry):
        self.callbacks.append(entry)


@pytest.mark.parametrize("kind", [None, Patcher, LoadingPatcher, CallbackPatcher])
def test_patching_never_touches_its_input(kind):
    model, reference, chain = Model(9), Model(9), []
    before, stem = snapshot(model), model.params["stem"]
    handle = ixi.apply_slabstream_offload(model, **plan())
    attached, hooks = snapshot(model), [*model.registered_hooks]
    source = original = kind(SimpleNamespace(diffusion_model=model)) if kind else model
    names = {*vars(original)}
    for _ in range(3):  # each input is attached, and managed after the first
        (source,) = PATCHER().patch_model(source, handle.config)
        source = source.clone() if kind is CallbackPatcher else source
        streamed = source.model.diffusion_model if kind else source
        chain.append((source, streamed))
        if hasattr(source, "load"):
            assert not streamed.registered_hooks
            source.load("cpu", 0, False, True)
            source.load("cpu", full_load=True)
            assert source.calls[-2:] == [(1, False)] * 2
    while chain:
        for patcher, streamed in chain:
            assert len(streamed.registered_hooks) == len(hooks) > 0
            assert_streams_exactly(streamed, reference)
        patcher.unpatch_model(unpatch_weights=False)
        assert streamed.registered_hooks
        patcher.unpatch_model()
        assert not kind or patcher.calls[-2:] == [{"unpatch_weights": False}, {}]
        assert not streamed.registered_hooks
        assert_streams_exactly(streamed, reference)
        assert np.shares_memory(streamed.params["stem"], stem)
        chain.pop()
    assert vars(original).keys() == names and not (kind and original.calls)
    assert model.registered_hooks == hooks and snapshot(model) == attached
    assert handle.close() and not model.registered_hooks and snapshot(model) == before


def test_node_contract():
    (streamed,) = PATCHER().patch_model(Model(9), vram_budget_gb=2.0)
    assert streamed.slabstream_session.handle.config == ixi.SlabStreamConfig(2.0)
    inputs = CONFIG.INPUT_TYPES()["required"]
    defaults = {name: options["default"] for name, (_, options) in inputs.items()}
    assert CONFIG().build_config(**defaults) == (ixi.SlabStreamConfig(),)
    assert inputs["residency"][0] == [*ixi.ResidencyStrategy]
    required, optional = PATCHER.INPUT_TYPES().values()
    assert required == {"model": PATCHER.RETURN_TYPES} == {"model": ("MODEL",)}
    assert optional["slabstream_config"] == CONFIG.RETURN_TYPES == ("SLABSTREAM_CONFIG",)
    assert (CONFIG.FUNCTION, PATCHER.FUNCTION) == ("build_config", "patch_model")
    assert CONFIG.CATEGORY == PATCHER.CATEGORY == "Ixapta/SlabStream"
    assert comfyui_nodes.NODE_DISPLAY_NAME_MAPPINGS.keys() == NODES.keys()


def test_no_heavy_imports_and_mit_license():
    assert not {"torch", "comfy"} & sys.modules.keys()
    text = Path(__file__, "../../LICENSE").resolve().read_text()
    assert text.startswith("MIT License") and 'PROVIDED "AS IS"' in text
