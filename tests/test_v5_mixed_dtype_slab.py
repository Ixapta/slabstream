from types import SimpleNamespace

import numpy as np
import pytest

import slabstream as ixs
from slabstream.mixed_dtype_slab import SlabDtype, SlabTensor

gate = ixs.cuda_build_gate
RNG = np.random.default_rng(7)


class Block:
    def __init__(self, parameters, buffers=()):
        self.parameters, self.buffers = dict(parameters), dict(buffers)
        self.named_parameters, self.named_buffers = self.parameters.items, self.buffers.items


def block(*names):
    return Block({name: RNG.normal(size=(9, 40)).astype(np.float32) for name in names})


def every_dtype(prefix):
    sizes = 15, 15, 8, 15, 15, 30, 30, 60, 120, 30, 60, 120, 15
    for dtype, size in zip(SlabDtype, sizes, strict=True):
        yield f"{prefix}.{dtype}", SlabTensor(RNG.integers(0, 256, size, np.uint8), dtype, (3, 5))


def assert_disjoint(layout):
    end = 0
    for item in layout.slices:
        assert item.byte_offset % 256 == 0 and item.byte_offset >= end
        end = item.byte_offset + item.byte_length
    assert end <= layout.slab_bytes


def assert_same_bits(source, slab, layout):
    assert_disjoint(layout)
    found = ixs.unpack_mixed_block_layout(slab, layout)
    assert {name: view.tobytes() for name, view in found.items()} == {
        name: getattr(tensor, "raw", tensor).tobytes()
        for name, tensor in (source.parameters | source.buffers).items()}


@pytest.fixture(scope="module")
def engine(tmp_path_factory):
    return ixs.load_v5_engine(ixs.build_v5_host_library(tmp_path_factory.mktemp("v5")))


def test_v3_round_trips(engine, monkeypatch):
    for count in (1, 127, 4095, 4096, 4097, 65536, 65537):
        bits = np.arange(count).astype(np.uint16)
        assert np.array_equal(engine.decode_v3(engine.encode_v3(bits)), bits)
    bits = ixs.slab_oracle.fp32_to_bf16(RNG.normal(0, 0.02, 262144).astype(np.float32))
    payload = engine.encode_v3(bits)
    assert np.array_equal(engine.decode_v3(payload), bits)
    assert payload.size / (2 * bits.size) <= 0.72
    monkeypatch.setattr(ixs.v5_native_bridge, "V5_ABI", (4, (64, 8656, 8, 64)))
    with pytest.raises(RuntimeError, match="ABI"):
        ixs.load_v5_engine(engine.library._name)


def test_damaged_payloads_are_refused(engine):
    payload = engine.encode_v3(np.arange(5000, dtype=np.uint16))
    for size in (0, 63, 64, 9000, payload.size - 1):
        with pytest.raises(RuntimeError, match="SIZE"):
            engine.decode_v3(payload[:size])
    for at in (0, 32, 40, 48, 56):
        damaged = payload.copy()
        damaged[at:at + 4] ^= 0xFF
        with pytest.raises(RuntimeError, match="OFFSET" if at else "MAGIC"):
            engine.decode_v3(damaged)


def test_staging_worker_copies_batches(engine):
    worker = ixs.v5_native_bridge.IxsPinnedStagingWorker(engine.library, threads=3)
    sources = [RNG.integers(0, 256, size, np.uint8) for size in (1, 4097, 3000000, 65536)]
    targets = [np.zeros_like(source) for source in sources]
    for half in (slice(2), slice(2, 4)):
        worker.copy_batch_async(targets[half], sources[half])
    worker.wait()
    assert all(map(np.array_equal, targets, sources))
    with pytest.raises(RuntimeError, match="size"):
        worker.copy_batch_async(targets, sources[::-1])


def test_cuda_build_verdicts(tmp_path):
    absent = ixs.compile_v5_cuda_engine(tmp_path, nvcc=tmp_path / "none")
    assert absent[:2] == (gate.ToolchainState.ABSENT, gate.Verdict.NOT_VERIFIED)
    result = ixs.compile_v5_cuda_engine(tmp_path)
    if gate.NVCC_PATH.is_file():
        assert result[:2] == (gate.ToolchainState.PRESENT, gate.Verdict.PASS), result.failures
    else:
        assert result == absent


def test_every_dtype_round_trips():
    source = Block(every_dtype("weight"), every_dtype("buffer"))
    slab, layout = ixs.pack_mixed_block_layout(source)
    assert_same_bits(source, slab, layout)
    with pytest.raises(ValueError, match="overlapping"):
        ixs.unpack_mixed_block_layout(slab, layout._replace(slices=layout.slices[:1] * 2))
    with pytest.raises(ValueError, match="unsupported"):
        ixs.pack_mixed_block_layout(Block({"x": np.zeros(2, np.complex64)}))


def test_lora_policies():
    base, adapters = block("attn.q", "mlp.up"), block("attn.q.lora_A", "attn.q.lora_B")
    full = Block(adapters.parameters | base.parameters)
    slab, plain = ixs.pack_mixed_block_layout(base)
    pinned_slab, pinned = ixs.pack_mixed_block_layout(full)
    assert pinned.slices == plain.slices and np.array_equal(pinned_slab, slab)
    assert dict(pinned.pinned_adapters).keys() == adapters.parameters.keys()
    packed_slab, packed = ixs.pack_mixed_block_layout(full, lora_policy="copacked")
    assert packed.slices[:2] == plain.slices
    assert_same_bits(full, packed_slab, packed)


def test_stage_discovery():
    double = [block("image.attn", "text.attn") for _ in range(2)]
    single = [block("mix.qkv") for _ in range(3)]
    model = SimpleNamespace(embed=[block("weight")], first=double, second=single)
    found = ixs.discover_model_stages(model)
    assert found[0] == ("first", (0, 1), 3072, ((SlabDtype.FP32, 4),))
    assert found[1][:2] == ("second", (0, 1, 2))
    inner = block("layers.0.attn")
    inner.layers = single
    [nested] = ixs.discover_model_stages(SimpleNamespace(model=inner))
    assert nested.path == "model.layers"
    [named] = ixs.discover_model_stages(model, explicit_attrs=["embed"])
    assert named.path == "embed"


def test_micro_slabs():
    source = block("norm.weight", "attn.to_q", "attn.to_k", "ff.net", "scale")
    names = []
    for role, layout in ixs.partition_micro_slabs(ixs.pack_mixed_block_layout(source)[1]):
        assert_disjoint(layout)
        names += (role, *(item.name for item in layout.slices))
    assert names == [
        "shared", "norm.weight", "scale", "attn", "attn.to_q", "attn.to_k", "mlp", "ff.net"]
