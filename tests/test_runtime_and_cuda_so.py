"""Sub-block streaming, stage priority, integer buffers, and the CUDA shared library."""

import tempfile
from ctypes import POINTER, c_int32, c_uint32, c_uint64, c_void_p
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import slabstream as ixi
from slabstream import v5_native_bridge as bridge
from slabstream.cuda_build_gate import NATIVE_ROOT, NVCC_PATH, BuildGateError

RAW, MICRO = "interleaved_raw", "micro_slab_split"


class Module:
    """Has the hook and naming methods of a torch module, over numpy arrays."""

    def __init__(self, params=(), buffers=(), **children):
        self.params, self.buffers, self.children = dict(params), dict(buffers), children
        self.pre, self.post = [], []
        self.named_parameters = partial(self.named, "params")
        self.named_buffers = partial(self.named, "buffers")
        self.register_forward_pre_hook = partial(self.add, self.pre)
        self.register_forward_hook = partial(self.add, self.post)
        vars(self).update(children)

    def named(self, kind):
        yield from getattr(self, kind).items()
        for path, child in self.children.items():
            yield from ((f"{path}.{name}", tensor) for name, tensor in child.named(kind))

    @staticmethod
    def add(hooks, function):
        hooks.append(function)
        return SimpleNamespace(remove=lambda: hooks.remove(function))

    def __call__(self, x):
        for hook in tuple(self.pre):
            hook(self, (x,))
        out = self.forward(x)
        for hook in tuple(self.post):
            hook(self, (x,), out)
        return out


class Layer(Module):
    def __init__(self, rng, width):
        super().__init__({"weight": rng.normal(size=width).astype("f4")})
        self.seen = []

    def forward(self, x):
        weight = self.params["weight"]
        self.seen.append(weight.ctypes.data)
        return np.tanh(np.roll(x, 1) + np.resize(x, weight.size) @ weight / 64 + weight[:x.size])


class Block(Module):
    def __init__(self, rng, width, shift, names=("attn", "mlp")):
        super().__init__({"shift": rng.normal(size=shift).astype("f4")},
                         **{name: Layer(rng, width) for name in names})
        self.seen = []

    def forward(self, x):
        for child in self.children.values():
            x = child(x)
        shift = self.params["shift"]  # while the block is active, after its children ran
        self.seen.append(shift.ctypes.data)
        return x * shift[:x.size]


WideBlock = partial(Block, names=("attn", "mlp", "ff"))


class Model(Module):
    def __init__(self, *stages, shift=64, kind=Block):
        rng = np.random.default_rng(11)
        super().__init__()
        for number, (depth, width) in enumerate(stages):
            blocks = [kind(rng, width, shift) for _ in range(depth)]
            setattr(self, f"stage_{number}", blocks)
            self.children |= {f"stage_{number}.{at}": block for at, block in enumerate(blocks)}

    @property
    def blocks(self):
        return [*self.children.values()]

    def forward(self, step):
        x = np.linspace(-1, 1, 64, dtype="f4") + step
        for block in self.blocks:
            x = block(x)
        return x


def attach(model, budget_bytes, residency, **options):
    return ixi.apply_slabstream_offload(
        model, budget_bytes / 2**30, activation_reserve_gb=0, residency=residency, **options)


def snapshot(model):
    return {name: (id(tensor), tensor.tobytes()) for kind in ("params", "buffers")
            for name, tensor in model.named(kind)}


def offsets(model, handle):
    """Check three steps against a plain model. Return each module's address in the arena."""
    memory, found = handle._arena.memory, {}
    for path, block in model.children.items():
        for name, module in (("shift", block), *block.children.items()):
            seen = np.array(module.seen[-3:]) - memory.ctypes.data
            assert len(seen) == 3 and (seen == seen[0]).all() and 0 <= seen[0] < memory.nbytes
            found[f"{path}.{name}"] = seen[0]
    return found


def assert_parity(model, reference):
    for step in range(3):
        out, expected = model(step), reference(step)
        assert np.isfinite(expected).all() and expected.any()
        assert out.tobytes() == expected.tobytes()


def test_micro_split_shrinks_the_ring_and_hooks_children():
    shape, layer = (8, 1024), 4096
    whole = 2 * layer + 256
    budget, stats = 4 * whole + whole // 2, {}
    for residency in (RAW, MICRO):
        model, reference = Model(shape), Model(shape)
        before = snapshot(model)
        handle = attach(model, budget, residency)
        stats[residency] = handle.stats
        assert handle.stats.peak_vram_bytes <= budget
        hooks = [[(len(module.pre), len(module.post)) for module in (block, block.attn, block.mlp)]
                 for block in model.blocks]
        if residency == MICRO:
            assert {entry[0] for entry in hooks} == {(0, 0)}  # each shift is resident
            assert {hook for entry in hooks for hook in entry[1:]} == {(0, 0), (1, 1)}
            block = model.blocks[hooks.index([(0, 0), (1, 1), (1, 1)])]
            assert block.attn.pre[0].args != block.mlp.pre[0].args
        else:
            assert {tuple(entry[1:]) for entry in hooks} == {((0, 0), (0, 0))}
        assert sum(pre for entry in hooks for pre, _ in entry) == handle.stats.streamed_slabs
        assert_parity(model, reference)
        offsets(model, handle)
        handle.close()
        assert not any(module.pre or module.post for block in model.blocks
                       for module in (block, block.attn, block.mlp))
        assert snapshot(model) == before
    raw, micro = stats[RAW], stats[MICRO]
    assert micro.slot_bytes == layer < raw.slot_bytes == whole
    assert micro.resident_bytes > raw.resident_bytes > 0
    assert micro.streamed_slabs > micro.streamed_blocks


@pytest.mark.parametrize("kind", [Block, WideBlock])
@pytest.mark.parametrize("shift", [64, 1024])
@pytest.mark.parametrize("ring_depth", [2, 3, 4])
@pytest.mark.parametrize("options", [
    {"residency": MICRO}, {"residency": "stream_all", "micro_slab_mode": "attn_mlp_split"},
], ids=str)
def test_children_never_evict_their_block(options, ring_depth, shift, kind):
    model, reference = (Model((5, 1024), (3, 512), shift=shift, kind=kind) for _ in range(2))
    whole = sum(tensor.nbytes for _, tensor in model.blocks[0].named_parameters())
    budget = ring_depth * whole + 600
    handle = attach(model, budget, ring_depth=ring_depth, **options)
    assert handle.stats.peak_vram_bytes <= budget
    assert_parity(model, reference)
    offsets(model, handle)
    ring = [slot for slot, *_ in handle._streamed]
    for block in model.blocks:
        if block.pre:  # the block holds its slot until the next one is prefetched
            units = [m.pre[0].args[0] for m in (block, *block.children.values()) if m.pre]
            held, *others = ring[units[0]:units[-1] + 2]
            assert held not in others
            assert ring_depth > 2 or len(units) == 1  # it takes the parts of its children
    assert (options["residency"] == MICRO and shift == 64) != any(b.pre for b in model.blocks)
    handle.close()


WAN = (*(f"{kind}_{name}" for kind in ("self", "cross") for name in "qkvo"), "mlp")
FLUX = "img_mod", "txt_mod", "img_proj", "txt_proj", "img_mlp", "txt_mlp"
FLUX_ATTN = "img_mod", "txt_mod", "img_attn", "txt_attn", "img_mlp", "txt_mlp"
FLUX_SINGLE = "norm", "proj_mlp", "attn", "proj_out"  # two of these have no role
NO_ROLES = "gate", "adapter", "projection"


@pytest.mark.parametrize("ring_depth", [2, 3])
@pytest.mark.parametrize("names", [WAN, FLUX, FLUX_ATTN, FLUX_SINGLE, NO_ROLES], ids="-".join)
def test_flat_children_never_leave_a_slab_to_their_block(names, ring_depth):
    depth, layer = 6, 4096
    model, reference = (Model((depth, 1024), kind=partial(Block, names=names)) for _ in range(2))
    before, whole = snapshot(model), len(names) * layer + 256
    # The ring, every shift, which is a parameter of its block, and two children.
    budget = (ring_depth + 2) * layer + depth * 256
    handle = attach(model, budget, MICRO, ring_depth=ring_depth)
    stats = handle.stats
    assert stats.peak_vram_bytes == budget
    assert stats.slot_bytes == layer < whole / 2
    assert not any(block.pre or block.post for block in model.blocks)
    hooked = [len(child.pre) for block in model.blocks for child in block.children.values()]
    assert sum(hooked) == stats.streamed_slabs == depth * len(names) - 2 and max(hooked) == 1
    assert_parity(model, reference)
    offsets(model, handle)
    # Children run in the order of the ring: each is sent once per step, and some for the next.
    assert 0 <= stats.uploaded_bytes - 3 * stats.streamed_bytes < ring_depth * layer
    handle.close()
    assert snapshot(model) == before


def test_flat_children_have_roles():
    mlp = {"mlp", "ffn", "img_mlp", "txt_mlp", "linear1", "linear2"}
    attn = {*WAN, *FLUX, *FLUX_ATTN} - mlp
    others = {"norm", "self_query", "img_model", "linear10"}
    block = Block(np.random.default_rng(0), 64, 64, sorted(attn | mlp | others))
    _, layout = ixi.pack_mixed_block_layout(block)
    found = {role: {item.name.partition(".")[0] for item in part.slices}
             for role, part in ixi.partition_micro_slabs(layout)}
    assert found == {"attn": attn, "mlp": mlp, "shared": others | {"shift"}}


class NormedBlock(Block):
    def __init__(self, rng, width, shift):
        super().__init__(rng, width, shift)
        self.norm = self.children["norm"] = Layer(rng, 64)


def test_small_shared_children_stay_resident():
    model, reference = (Model((6, 1024), kind=NormedBlock) for _ in range(2))
    handle = attach(model, 3 * 4096 + 6 * 512, MICRO)
    assert not any(module.pre for block in model.blocks for module in (block, block.norm))
    assert handle.stats.streamed_slabs == 12
    assert_parity(model, reference)
    handle.close()


def test_sdist_manifest():
    lines = Path(__file__, "../../MANIFEST.in").resolve().read_text().splitlines()
    assert {"include LICENSE", "include README.md", "recursive-include native *",
            "recursive-include comfyui_nodes *.py"} <= {*lines}


class ContainerBlock(Block):
    """Its mlp is like a torch ModuleList: it takes hooks, but only the block runs its content."""

    def __init__(self, *arguments):
        super().__init__(*arguments)

        def _forward_unimplemented(x):
            raise NotImplementedError
        self.mlp_run, self.mlp.forward = self.mlp.forward, _forward_unimplemented

    def forward(self, x):
        x = self.mlp_run(self.attn(x))
        self.seen.append(self.params["shift"].ctypes.data)
        return x * self.params["shift"]


@pytest.mark.parametrize("ring_depth", [2, 3])
def test_containers_stream_with_their_block(ring_depth):
    model, reference = (Model((6, 1024), kind=ContainerBlock) for _ in range(2))
    budget = (ring_depth + 1) * 8448
    handle = attach(model, budget, MICRO, ring_depth=ring_depth)
    assert handle.stats.peak_vram_bytes <= budget
    assert any(block.pre for block in model.blocks)
    assert not any(block.mlp.pre for block in model.blocks)
    assert_parity(model, reference)
    offsets(model, handle)
    handle.close()


@pytest.mark.parametrize("residency", [RAW, MICRO])
def test_heavy_stages_stay_resident_first(residency):
    stages = (6, 512), (8, 1536)  # the light stage comes first
    model, reference = Model(*stages), Model(*stages)
    heavy = 2 * 6144 + 256
    budget = 6 * heavy + 512
    handle = attach(model, budget, residency)
    assert handle.stats.peak_vram_bytes <= budget
    assert_parity(model, reference)
    ring = 3 * handle.stats.slot_bytes
    kept = {name for name, at in offsets(model, handle).items() if at >= ring}
    light = {f"stage_0.{at}.{name}" for at in range(6) for name in ("attn", "mlp")} & kept
    assert 2048 * len(light) < 6144  # only room that no heavy layer fits in
    whole = {at for at in range(8) if {f"stage_1.{at}.attn", f"stage_1.{at}.mlp"} <= kept}
    assert whole == ({0, 2, 5} if residency == RAW else {0, 2, 5, 7})  # spread out
    handle.close()


class NormBlock(Module):
    def __init__(self, rng, *_):
        integers = partial(rng.integers, -99, 99, 64)
        norm = Module(buffers={
            "num_batches_tracked": np.array(2**40 + int(rng.integers(99)), "i8"),
            "mask": rng.random(64) < 0.5, "active": np.array(True)})
        super().__init__({"table": integers(dtype="i4")}, {"steps": integers(dtype="i8")},
                         norm=norm, mlp=Module({"weight": integers(dtype="i2")}))

    def forward(self, x):
        norm, table = self.norm.buffers, self.params["table"]
        assert norm["num_batches_tracked"].shape == norm["active"].shape == ()
        x = np.where(norm["mask"] & norm["active"], x, x * table)
        x = x + self.buffers["steps"] * self.mlp.params["weight"]
        return (x % 1021 + norm["num_batches_tracked"] % 97).astype("f4")


def test_integer_and_bool_tensors_round_trip():
    source = NormBlock(np.random.default_rng(3))
    slab, layout = ixi.pack_mixed_block_layout(source)
    found = ixi.unpack_mixed_block_layout(slab, layout)
    tensors = dict([*source.named_parameters(), *source.named_buffers()])
    assert {str(tensor.dtype) for tensor in tensors.values()} == {"int16", "int32", "int64", "bool"}
    assert found.keys() == tensors.keys()
    for item in layout.slices:
        view, tensor = found[item.name], tensors[item.name]
        assert (view.dtype, view.shape, view.tobytes()) == (
            tensor.dtype, tensor.shape, tensor.tobytes())
        assert np.shares_memory(view, slab) and item.byte_offset % 256 == 0


@pytest.mark.parametrize("residency", [RAW, MICRO, "stream_all"])
def test_integer_and_bool_tensors_stream(residency):
    models = [Model((7, 0), kind=NormBlock) for _ in range(2)]
    before = snapshot(models[0])
    handle = attach(models[0], 9000, residency)
    assert handle.stats.streamed_blocks and handle.stats.peak_vram_bytes <= 9000
    assert_parity(*models)
    handle.close()
    assert snapshot(models[0]) == before


def test_cuda_build_argv(tmp_path):
    target = tmp_path / "x.so"
    for arch in ("sm_86", "sm_89", "sm_120"):
        for level in range(4):
            argv = ixi.v5_cuda_build_argv(target, arch=arch, opt_level=level)
            assert argv[0] == NVCC_PATH and argv[-2:] == ["-o", target]
            assert argv[argv.index("-Xcompiler") + 1] == "-fPIC,-pthread"
            assert {"--shared", "--fmad=false", f"-O{level}", f"-arch={arch}", "-std=c++20",
                    "--ptxas-options=-v,--warn-on-spills,--warn-on-local-memory-usage",
                    NATIVE_ROOT / "kernels/ixs_slabstream_cuda.cu"} <= {*argv}
    for bad in {"arch": "sm_75"}, {"opt_level": 4}, {"opt_level": -1}, {"opt_level": True}:
        with pytest.raises(BuildGateError):
            ixi.build_v5_cuda_library(tmp_path, **bad)
    with pytest.raises(BuildGateError, match="no nvcc"):
        ixi.build_v5_cuda_library(tmp_path, nvcc=tmp_path / "none")
    with pytest.raises(BuildGateError, match="inside the repository"):
        ixi.build_v5_cuda_library(NATIVE_ROOT / "build")


def test_cuda_build_gates_and_caches(tmp_path, monkeypatch):
    nvcc, runs = tmp_path / "nvcc", []
    nvcc.touch()

    def run(status, spill, commands, build_dir):
        [argv] = commands
        runs.append(argv)
        build_dir.mkdir(parents=True, exist_ok=True)
        argv[-1].write_text("built")
        assert argv[-1].parent == build_dir
        return [(status, "", "".join(
            f"ptxas info : Compiling entry function '{kernel}' for 'sm_86'\n"
            f"ptxas info : Used 9 registers, {spill} bytes spill\n"
            for kernel in bridge.V5_KERNELS))]
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    build = partial(ixi.build_v5_cuda_library, arch="sm_86", nvcc=nvcc)
    cache = tmp_path / "slabstream_v5_cache"
    for place in tmp_path, tmp_path / "none":
        cache.symlink_to(place)
        with pytest.raises(BuildGateError, match="link"):
            build()
        cache.unlink()
    for status, spill in ((1, 0), (0, 8)):
        monkeypatch.setattr(bridge, "_run_all", partial(run, status, spill))
        with pytest.raises(BuildGateError, match="nvcc returned"):
            build()
        assert not [*tmp_path.rglob("*.so")]
    monkeypatch.setattr(bridge, "_run_all", partial(run, 0, 0))
    target = build()
    assert target == build() and len(runs) == 3
    assert target.name == "libixs_v5_cuda.so" and target.parent.name.startswith("sm_86_")
    assert target.parents[1] == cache
    with pytest.raises(BuildGateError, match="opt_level"):
        build(opt_level="3")  # has the cache key of 3
    assert build(opt_level=2) != target and [*target.parent.glob("*.so")] == [target]


TYPES = {"P": c_void_p, "I": c_uint32, "Q": c_uint64, "O": POINTER(c_void_p)}
CUDA_ABI = dict(entry.split(":") for entry in """
    engine_destroy:P engine_attach:PQIPQIO engine_create_owned:QIQIO engine_slot_ptr:PI
    async_h2d_raw:PIPQ async_h2d_staging:PIPQ launch_v3_decode_dev:PIP decode_from_staging_v3:PII
    async_h2d_and_decode_v3:PIIPQ wait_ready:PIP release_slot:PIP poison_slot_nan:PI
    inject_spin:PIQ get_stats:PP""".split())


def assert_cuda_abi(library):
    assert len(CUDA_ABI) == 14
    for name, argtypes in CUDA_ABI.items():
        function = getattr(library, f"ixs_cuda_{name}")
        assert function.argtypes == [TYPES[code] for code in argtypes]
        assert function.restype is {
            "engine_destroy": None, "engine_slot_ptr": c_void_p}.get(name, c_int32)


def test_signatures_offline(tmp_path):
    host = [f"ixs_{name}" for name in bridge._SIGNATURES]
    names = [*host, *(f"ixs_cuda_{name}" for name in CUDA_ABI)]
    library = SimpleNamespace(**{name: SimpleNamespace() for name in names})
    assert_cuda_abi(bridge._bind_v5_library(library))
    loaded = ixi.load_v5_engine(ixi.build_v5_host_library(tmp_path, 0)).library
    assert all(getattr(loaded, name).argtypes is not None for name in host)
    assert not hasattr(loaded, "ixs_cuda_engine_attach")


def test_real_cuda_library(tmp_path):
    build = partial(ixi.build_v5_cuda_library, output_dir=tmp_path, arch="sm_89")
    if not NVCC_PATH.is_file():
        with pytest.raises(BuildGateError, match="no nvcc"):
            build()
        return
    engine = ixi.load_v5_engine(target := build())
    assert build(nvcc=tmp_path / "none") == target  # cached
    assert_cuda_abi(engine.library)
    assert engine.library.ixs_cuda_engine_slot_ptr(None, 0) is None
    bits = np.random.default_rng(5).integers(0, 2**16, 9999, np.uint16)
    assert (engine.decode_v3(engine.encode_v3(bits)) == bits).all()
