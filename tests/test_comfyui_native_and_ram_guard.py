"""Pinned host memory stays in its budget, and a ComfyUI2 patcher neither pins nor casts."""

import ast
import os
import sys
import tempfile
from contextlib import nullcontext
from functools import partialmethod
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import setup
from comfyui_nodes import slabstream_nodes as nodes
from slabstream import slabstream_runtime as runtime
from slabstream.slabstream_runtime import (
    ExecutionBackend, SlabStreamConfig, SlabStreamError, SlabStreamHandle,
)

WIDTH, SLAB = 1024, 8192  # a block is two float32 weights
SIMULATED = ExecutionBackend.CPU_SIMULATED


class Layer:
    """A comfy op. Those of manual_cast always cast, the others on demand."""

    def __init__(self, rng, casts=0):
        self.weight = rng.normal(size=WIDTH).astype("f4")
        self.comfy_cast_weights, self.weight_function = bool(casts), []


class Block:
    named_buffers = {}.items

    def __init__(self, rng, hooks):
        self.attn, self.mlp, self.hooks = Layer(rng), Layer(rng), hooks

    def named_parameters(self):
        return [("attn.weight", self.attn.weight), ("mlp.weight", self.mlp.weight)]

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
        x = np.tanh(np.roll(x, 1) * self.attn.weight + self.mlp.weight)
        self.fire(1, (x,), x)
        return x


class Model:
    named_buffers = {}.items

    def __init__(self, depth=8):
        rng, self.hooks = np.random.default_rng(5), []
        self.blocks = [Block(rng, self.hooks) for _ in range(depth)]

    def named_parameters(self):
        return [(f"blocks.{at}.{name}", weight) for at, block in enumerate(self.blocks)
                for name, weight in block.named_parameters()]

    def modules(self):
        return [layer for block in self.blocks for layer in (block.attn, block.mlp)]

    def __call__(self, step):
        x = np.linspace(-1, 1, WIDTH, dtype="f4") + step
        for block in self.blocks:
            x = block(x)
        return x


def config(pinned_slabs=2.5):
    return SlabStreamConfig(4.5 * SLAB / 2**30, 0, host_pin_budget_gb=pinned_slabs * SLAB / 2**30)


def assert_streams_exactly(streamed, reference=Model()):
    for step in range(3):
        assert streamed(step).tobytes() == reference(step).tobytes() != reference(9).tobytes()


def test_pins_within_the_budget_and_streams_the_rest_unpinned(monkeypatch):
    staged = {"pin": [], "stage_unpinned": []}
    for name, sizes in staged.items():
        monkeypatch.setattr(runtime._HostArena, name,
                            lambda self, slab, sizes=sizes: sizes.append(slab.nbytes) or slab)
    model = Model()
    handle = SlabStreamHandle(model, config())
    stats, budget = handle.stats, int(handle.config.host_pin_budget_gb * 2**30)
    assert stats.slot_bytes == SLAB and stats.streamed_slabs >= 6
    assert staged["pin"] == [SLAB] * 2  # a third does not fit in 2.5 slabs
    assert staged["stage_unpinned"] == [SLAB] * (stats.streamed_slabs - 2)
    assert stats.host_pinned_bytes == 2 * SLAB <= budget < 3 * SLAB
    assert handle.backend_active is handle.backend is SIMULATED and stats.slabs_streamed == 0

    reference, counts = Model(), [0]
    for step in range(4):
        assert model(step).tobytes() == reference(step).tobytes()
        counts.append(stats.slabs_streamed)
        assert stats.host_pinned_bytes <= budget
    loads = np.diff(counts)
    assert (loads > 0).all() and (loads[1:] == stats.streamed_slabs).all()
    assert stats.uploaded_bytes == stats.slabs_streamed * SLAB
    handle.close()
    assert_streams_exactly(model)

    roomy = SlabStreamHandle(model, config(pinned_slabs=99))
    assert roomy.stats.host_pinned_bytes == roomy.stats.streamed_bytes
    roomy.close()


@pytest.mark.parametrize("budget", [0, -1, float("inf"), float("nan")])
def test_refuses_a_pin_budget_that_is_not_positive_and_finite(budget):
    assert SlabStreamConfig().host_pin_budget_gb == 4.0
    with pytest.raises(SlabStreamError, match="host_pin_budget_gb"):
        SlabStreamConfig(host_pin_budget_gb=budget)


class Tensor:
    """What _TorchArena asks of a torch tensor."""

    def __init__(self, data, pinned=0):
        self.data, self.pinned, self.nbytes = data, pinned, data.nbytes

    def is_pinned(self):
        return self.pinned

    def pin_memory(self):
        return Tensor(self.data.copy(), 1)

    def __getitem__(self, key):
        return Tensor(self.data[key], self.pinned)

    def copy_(self, source, **_):
        self.data[:] = source.data


def test_unpinned_slabs_cross_a_bounce_buffer_per_slot():
    log, arena = [], object.__new__(runtime._TorchArena)
    events = [[SimpleNamespace(synchronize=lambda slot=slot: log.append(slot))
               for slot in range(2)] for _ in range(2)]
    vars(arena).update(
        torch=SimpleNamespace(uint8=np.uint8, from_numpy=Tensor,
                              empty=lambda size, dtype: Tensor(np.zeros(size, dtype))),
        cuda=SimpleNamespace(stream=nullcontext), filled=events[0], done=events[1],
        stream=SimpleNamespace(wait_event=id, record_event=id),
        depth=2, slot_bytes=8, memory=Tensor(np.zeros(16, np.uint8)))
    pinned, pageable = arena.pin(np.arange(8, dtype=np.uint8)), np.arange(6, dtype=np.uint8) + 9
    arena.upload(0, pinned, 0)
    assert arena._bounce is None and not log  # pinned slabs go as they are
    arena.upload(1, arena.stage_unpinned(pageable), 0)
    arena.upload(1, arena.stage_unpinned(pageable[::-1].copy()), 0)
    assert log == [1, 1]  # the last copy from the buffer ends before the next one fills it
    assert [(buffer.pinned, buffer.nbytes) for buffer in arena._bounce] == [(1, 8)] * 2
    assert arena.memory.data.tolist() == [*range(8), *pageable[::-1], 0, 0]


class ComfyPatcher:
    """A lowvram load of comfy.model_patcher.ModelPatcher: every layer casts and is pinned."""

    backup = {}

    def __init__(self, model):
        self.model, self.pinned, self.unpinned, self.loads = model, [], 0, []

    def clone(self):
        return type(self)(self.model)

    def pin_weight_to_device(self, key):
        self.pinned.append(key)

    def unpin_all_weights(self):
        self.unpinned += 1
        self.pinned.clear()

    def load(self, device, lowvram_model_memory=0, **options):
        self.loads.append((lowvram_model_memory, options["full_load"]))
        for at, layer in enumerate(self.model.diffusion_model.modules()):
            if not hasattr(layer, "prev_comfy_cast_weights"):
                layer.prev_comfy_cast_weights, layer.comfy_cast_weights = (
                    layer.comfy_cast_weights, True)
            self.pin_weight_to_device(f"diffusion_model.{at}.weight")

    def unpatch_model(self, **options):
        self.unpin_all_weights()


def test_comfyui2_patcher_neither_pins_nor_casts_what_streams():
    source = Model()
    lora, manual_cast, *unpatched = range(16)
    source.modules()[lora].weight_function.append(lambda weight: weight)
    source.modules()[manual_cast].comfy_cast_weights = True
    (patched,) = nodes.SlabStreamModelPatcher().patch_model(
        ComfyPatcher(SimpleNamespace(diffusion_model=source)), config())
    session, streamed = patched.slabstream_session, patched.model.diffusion_model
    casts = lambda: [layer.comfy_cast_weights for layer in streamed.modules()]  # noqa: E731
    assert session.backend_active is None and session.slabs_streamed == 0

    unpinned = patched.unpinned
    patched.load("cpu", 0, full_load=True)
    patched.load("cpu", full_load=True)
    assert patched.loads == [(1, False)] * 2 and patched.unpinned == unpinned + 2
    assert not patched.pinned  # pin_weight_to_device did nothing during the loads
    patched.pin_weight_to_device("later")
    assert patched.pinned == ["later"]
    assert casts() == [True, True] + [False] * len(unpatched)
    assert len(session._saved_cast_weights) == len(unpatched)

    assert session.backend_active is SIMULATED and session.slabs_streamed == 0
    assert_streams_exactly(streamed)
    stats = session.handle.stats
    assert session.slabs_streamed == stats.slabs_streamed >= stats.streamed_slabs >= 6
    assert stats.host_pinned_bytes == 2 * SLAB

    patched.unpatch_model(unpatch_weights=False)  # comfy keeps the model loaded
    assert streamed.hooks and casts() == [True, True] + [False] * len(unpatched)
    patched.unpatch_model()
    assert not streamed.hooks and casts() == [True] * 16 and not session._saved_cast_weights
    assert_streams_exactly(streamed)
    assert not source.hooks and not any(layer.comfy_cast_weights for layer in source.modules()[2:])


def test_discovers_the_first_cuda_library_without_torch(tmp_path, monkeypatch):
    name, cache = "libixs_v5_cuda.so", tmp_path / "slabstream_v5_cache"
    given, named, bundled = (tmp_path / at for at in ("given.so", "named.so", f"_native/{name}"))
    old, new, other = cache / "old" / name, cache / "new" / name, tmp_path / "other" / "x" / name

    def load(path):
        symbol = path.read_text()
        if not symbol:
            raise OSError(path)
        return SimpleNamespace(path=path, library=SimpleNamespace(**{symbol: 1}))

    def write(path, symbol="ixs_cuda_engine_attach"):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(symbol)
        return path

    monkeypatch.setattr(runtime, "load_v5_engine", load)
    monkeypatch.setattr(runtime, "__file__", str(tmp_path / "slabstream_runtime.py"))
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    monkeypatch.setenv("IXS_V5_CUDA_LIBRARY", str(named))
    discover = runtime.discover_v5_cuda_engine
    assert discover() is discover(tmp_path / "absent.so") is None

    cache.symlink_to(write(other).parents[1], target_is_directory=True)
    assert discover() is None  # a cache that someone else could have made
    cache.unlink()
    os.utime(write(old), (1, 1))
    for path in (new, bundled, named):  # each one comes before those written so far
        assert write(path) == discover().path
    assert discover(write(given)).path == given
    assert discover(write(given, "ixs_host_engine")) is None  # no CUDA engine in it
    assert discover(write(given, "")) is None  # it does not load
    assert "torch" not in sys.modules


def test_session_loads_an_engine_for_torch_models_only(monkeypatch):
    engine, loaded, made = object(), [], []
    session = nodes.SlabStreamSession(Model(), config(), engine_loader=lambda: loaded.append(1))
    assert session.lib is None and session.backend_active is None and session.slabs_streamed == 0
    session.start()
    assert not loaded and session.backend_active is SIMULATED  # NumPy models need no engine
    session.handle.close()
    assert nodes.SlabStreamSession(Model(), config()).engine_loader is (
        runtime.discover_v5_cuda_engine)

    torch_like = SimpleNamespace(
        named_parameters=lambda: [("weight", SimpleNamespace(untyped_storage=None))])
    monkeypatch.setattr(nodes, "SlabStreamHandle", lambda root, config, lib: made.append(lib))
    nodes.SlabStreamSession(torch_like, config(), engine_loader=lambda: engine).start()
    nodes.SlabStreamSession(torch_like, config(), engine_loader=None).start()
    nodes.SlabStreamSession(torch_like, config(), lib=engine, engine_loader=loaded.append).start()
    assert made == [engine, None, engine] and not loaded
    assert "torch" not in sys.modules


def test_distribution_nests_the_nodes_below_the_package():
    tree = ast.parse(Path(setup.__file__).read_text())
    imports = [node for node in tree.body if isinstance(node, (ast.Import, ast.ImportFrom))]
    assert {getattr(node, "module", None) or node.names[0].name for node in imports} == {
        "shutil", "pathlib"}
    options = setup.build_distribution_kwargs(base_build_py=object)
    nested = f"{setup.PACKAGE}.comfyui_nodes"
    assert options["packages"] == [setup.PACKAGE, nested]  # no top-level comfyui_nodes
    assert not {"comfyui_nodes"} & {*options["packages"], *options["package_dir"]}
    assert options["package_dir"] == {
        setup.PACKAGE: f"src/{setup.PACKAGE}", nested: "comfyui_nodes"}
    assert options.keys() == setup.build_setup_kwargs(base_build_py=object).keys()
    main = ast.unparse(tree.body[-1])
    assert main.startswith("if __name__ == '__main__':")
    assert "setup(**build_distribution_kwargs())" in main and "build_setup_kwargs" not in main
