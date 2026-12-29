from __future__ import annotations

import ast
import dataclasses
import hashlib
import inspect
import itertools
import json
import math
import struct

import numpy as np
import pytest

import slabstream as package
from slabstream import (
    bench_contract as bench, dit_catalog as catalog, slab_oracle as oracle,
)
from slabstream.slab_oracle import CodecMode, SlabFormatError

PACKED = (CodecMode.PACKED_NF4, CodecMode.PACKED_INT4)
STREAMER = bench.PolicyId.STATIC_SLAB_STREAMER


def gaussian_bits(count: int, seed: int = 7) -> np.ndarray:
    values = np.random.default_rng(seed).normal(0.0, 0.02, count).astype(np.float32)
    return oracle.fp32_to_bf16(values)


def golden_bits(count: int = 5000) -> np.ndarray:
    mixed = np.arange(count, dtype=np.uint32) * np.uint32(2654435761)
    return ((mixed >> np.uint32(17)) & np.uint32(0xBFFF)).astype(np.uint16)


# Unlimited Huffman codes for these counts would need 18 bits.
SKEWED = np.repeat(np.arange(19, dtype=np.uint16) << 7, [1, *(2**n for n in range(18))])


@pytest.mark.parametrize("bits", [
    np.arange(65536, dtype=np.uint16), np.full(9000, 0x3C80, dtype=np.uint16), SKEWED,
    *(golden_bits(n) for n in (1, 127, 128, 129, 4095, 4096, 4097)),
])
def test_lossless_round_trip_is_bit_identical(bits: np.ndarray):
    payload = oracle.encode_bf16_lossless(bits)
    decoded = oracle.decode_bf16_lossless(payload)
    assert decoded.dtype == np.uint16 and np.array_equal(decoded, bits)
    assert not np.shares_memory(decoded, bits)
    assert not np.shares_memory(decoded, np.frombuffer(payload, np.uint8))


def test_gaussian_ratio_counts_all_overhead(record_property):
    bits = gaussian_bits(1 << 20)
    payload = oracle.encode_bf16_lossless(bits)
    assert np.array_equal(oracle.decode_bf16_lossless(payload), bits)
    report = oracle.describe_payload(payload)
    assert report.ratio == len(payload) / bits.nbytes <= 0.75
    record_property("lossless_ratio", report.ratio)
    assumed = catalog.build_assumed_parameters().lossless_bits_per_weight
    assert assumed.low <= 16 * report.ratio <= assumed.high


@pytest.mark.parametrize(("mode", "size", "digest"), [
    (CodecMode.LOSSLESS_BF16, 9844,
     "e6841e20c08903be8d86f8425a41c19a4fa64b64edb0ff12735bdb630d254bb0"),
    (CodecMode.PACKED_NF4, 2722,
     "31c1c58e43205468ffeb8e4f812ba412abb94496f91ffbc386d6169af4b0da93"),
    (CodecMode.PACKED_INT4, 2722,
     "a988877797e9cec90518ff233a01730f617173091e076941316811f743049870"),
])
def test_golden_payload_layout_is_pinned(mode: CodecMode, size: int, digest: str):
    first = oracle.encode_slab(golden_bits(), mode)
    assert first == oracle.encode_slab(golden_bits(), mode)
    assert (len(first), hashlib.sha256(first).hexdigest()) == (size, digest)


def scalar_dequantize(payload: bytes, mode: CodecMode) -> list[int]:
    """Independent scalar decoder written from the documented byte layout."""
    count = struct.unpack_from("<Q", payload, 8)[0]
    codes_at = 64 + 2 * math.ceil(count / 64)
    table = oracle.PACKED_CODEBOOKS[mode].tolist()
    result = []
    for i in range(count):
        code = payload[codes_at + i // 2] >> (4 * (i % 2)) & 15
        scale_bits = struct.unpack_from("<H", payload, 64 + 2 * (i // 64))[0]
        scale = struct.unpack("<f", struct.pack("<I", scale_bits << 16))[0]
        # The double product is exact, so packing it rounds once to FP32.
        raw = struct.unpack("<I", struct.pack("<f", table[code] * scale))[0]
        high, low = raw >> 16, raw & 0xFFFF
        result.append(high + int(low > 0x8000 or (low == 0x8000 and high & 1 == 1)))
    return result


@pytest.mark.parametrize("mode", PACKED)
@pytest.mark.parametrize("bits", [gaussian_bits(6400), golden_bits(4097), np.zeros(65, np.uint16)])
def test_packed_payload_is_exact_and_dequantizes_deterministically(mode, bits):
    fields = oracle.quantize_packed4(bits, mode)
    payload = oracle.encode_packed4(bits, mode)
    stored = oracle.unpack_fields(payload)
    assert stored.codes.dtype == np.uint8 and stored.scales.dtype == np.uint16
    assert np.array_equal(stored.codes, fields.codes)
    assert np.array_equal(stored.scales, fields.scales)
    decoded = oracle.decode_packed4(payload)
    assert decoded.dtype == np.uint16 and decoded.tolist() == scalar_dequantize(payload, mode)
    assert not np.shares_memory(decoded, bits)
    claim = oracle.describe_payload(payload).exactness_claim
    assert claim.startswith("Lossy relative to the original BF16 weights")


def test_packed_modes_cost_four_and_a_quarter_bits_and_are_lossy():
    bits = gaussian_bits(6400)
    for mode in PACKED:
        payload = oracle.encode_packed4(bits, mode)
        assert 8 * (len(payload) - oracle.HEADER_BYTES) == 4.25 * bits.size
        assert oracle.count_differing_bits(oracle.decode_packed4(payload), bits) > 0
    assert "LOSSY relative to the original BF16 weights" in oracle.__doc__


@pytest.mark.parametrize("mode", PACKED)
@pytest.mark.parametrize("bad", [0x7F80, 0xFF80, 0x7FC1])
def test_quantizer_rejects_non_finite(mode: CodecMode, bad: int):
    bits = gaussian_bits(130)
    bits[129] = bad
    with pytest.raises(SlabFormatError):
        oracle.encode_packed4(bits, mode)


def patched(payload: bytes, layout: str, offset: int, value: int) -> bytes:
    damaged = bytearray(payload)
    struct.pack_into(layout, damaged, offset, value)
    return bytes(damaged)


HEADER_DAMAGE = [
    ("<I", 0, 0), ("<H", 4, 2), ("<H", 6, 9), ("<Q", 8, 0), ("<Q", 8, 2**63), ("<Q", 16, 2**40),
    ("<Q", 24, 2**62), *(("<Q", 32 + 8 * i, v) for i in range(4) for v in (1, 2**63)),
]


@pytest.mark.parametrize("mode", list(CodecMode))
def test_truncation_and_header_damage_raise(mode: CodecMode):
    payload = oracle.encode_slab(golden_bits(4097), mode)
    damaged = [payload[:n] for n in (0, 63, 64, 400, len(payload) - 1)] + [payload + b"\0"]
    damaged += [patched(payload, *case) for case in HEADER_DAMAGE]
    for candidate in damaged:
        with pytest.raises(SlabFormatError):
            oracle.decode_slab(candidate)


def test_every_corrupt_table_or_lane_offset_byte_raises():
    payload = oracle.encode_bf16_lossless(golden_bits(300))
    for offset, mask in itertools.product(range(64, 64 + 256 + 72), (0x01, 0x80, 0xFF)):
        with pytest.raises(SlabFormatError):
            oracle.decode_slab(patched(payload, "<B", offset, payload[offset] ^ mask))


def test_codec_mismatch_bad_scale_and_nonzero_padding_raise():
    lossless = oracle.encode_bf16_lossless(golden_bits(129))
    packed = oracle.encode_packed4(golden_bits(129), CodecMode.PACKED_NF4)
    verbatim_at = struct.unpack_from("<Q", lossless, 56)[0]
    for decode, payload in (
        (oracle.decode_packed4, lossless), (oracle.decode_bf16_lossless, packed),
        (oracle.decode_slab, patched(packed, "<H", 64, 0x7F80)),
        (oracle.decode_slab, patched(packed, "<B", len(packed) - 1, 0xF0)),
        (oracle.decode_slab, patched(lossless, "<B", verbatim_at - 1, 1)),
    ):
        with pytest.raises(SlabFormatError):
            decode(payload)


RESIDENT_SLAB = {
    CodecMode.LOSSLESS_BF16: lambda bits, mode: bits,
    **dict.fromkeys(PACKED, lambda bits, mode: oracle.dequantize_packed4(
        oracle.quantize_packed4(bits, mode))),
}


@pytest.mark.parametrize("mode", list(CodecMode))
@pytest.mark.parametrize("width", [6144, 5120])
def test_resident_and_disk_streamed_forwards_match(width: int, mode: CodecMode, tmp_path):
    shape = oracle.BlockShape(width, tile=4, ffn_tile=4)
    hidden = np.random.default_rng(1).normal(size=(2, width)).astype(np.float32)
    originals = [gaussian_bits(shape.elements, seed) for seed in range(3)]
    slabs = [RESIDENT_SLAB[mode](bits, mode) for bits in originals]
    resident = hidden
    for index, bits in enumerate(slabs):
        resident = oracle.reference_block_forward(resident, bits, shape)
        for part, tile in enumerate(np.split(originals[index], [32768, 65536])):
            (tmp_path / f"{index}-{part}.slab").write_bytes(oracle.encode_slab(tile, mode))

    ring = oracle.SlabRing(2, shape.elements)
    assert ring.loads == 0 and not ring.slots.any()
    stored = ([p.read_bytes() for p in sorted(tmp_path.glob(f"{i}-*"))] for i in range(3))
    streamed = oracle.streamed_forward(hidden, stored, shape, ring)
    assert np.array_equal(resident.view(np.uint32), streamed.view(np.uint32))
    assert not np.array_equal(resident, hidden)
    # Block 2 replaced block 0, and a rejected load leaves the ring as it was.
    with pytest.raises(SlabFormatError):
        ring.load([(tmp_path / "0-0.slab").read_bytes()])
    assert ring.loads == 3 and np.array_equal(ring.slots, [slabs[2], slabs[1]])

    decoded = ring.slots[1]
    clean = oracle.verify_forward_parity(hidden, slabs[1], decoded, shape, mode)
    assert (clean.differing_bits, clean.differing_weight_bits) == (0, 0)
    # The largest projection weight never quantizes to zero.
    decoded[width + np.argmax(decoded[width : 2 * width] & 0x7FFF)] ^= 0x0080
    flipped = oracle.verify_forward_parity(hidden, slabs[1], decoded, shape, mode)
    assert flipped.differing_bits > 0 and flipped.differing_weight_bits == 1
    with pytest.raises(SlabFormatError):
        oracle.verify_forward_parity(hidden, decoded, decoded[:], shape, mode)


def test_reference_kernel_has_no_blas_operation():
    nodes = list(ast.walk(ast.parse(inspect.getsource(oracle))))
    called = {n.attr for n in nodes if isinstance(n, ast.Attribute)}
    assert not any(isinstance(n, ast.MatMult) for n in nodes)
    assert called.isdisjoint({"matmul", "dot", "vdot", "inner", "einsum", "tensordot", "linalg"})


def test_catalog_sizes_and_provenance():
    image_32b, moe, image_20b, declared = catalog.build_model_catalog()
    for model, exact, target, tolerance in (
        (image_32b, (8 * 26 + 48 * 13) * 6144**2, 32e9, 0.03),
        (moe, 40 * (8 * 5120**2 + 2 * 5120 * 13824), 14e9, 0.03),
        (image_20b, 60 * 36 * 3072**2, 20e9, 0.05), (declared, 48 * (22 * 10**9 // 48), 22e9, 1e-6),
    ):
        assert catalog.summarize_footprint(model).block_params_per_expert == exact
        assert abs(exact - target) / target <= tolerance
    assert (moe.experts, [b.normalized_timestep for b in moe.boundaries]) == (2, [0.875, 0.9])
    assert declared.groups[0].stored_provenance is catalog.ProvenanceKind.BRIEF_DECLARED
    footprint = catalog.summarize_footprint(image_32b)
    assert abs(footprint.bf16_bytes_per_expert - 64e9) / 64e9 <= 0.05
    assert abs(footprint.packed4_bytes_per_expert - 17e9) / 17e9 <= 0.05
    for bound in vars(catalog.build_assumed_parameters()).values():
        assert bound.low < bound.nominal < bound.high
        assert bound.provenance is catalog.ProvenanceKind.ASSUMED


@pytest.mark.parametrize(("transfer", "decode", "compute", "uses_slot", "slots", "expected"), [
    ([4, 4, 4], [1], [2], [True], 2, 15),  # transfer-bound: 3 * 4 + 1 + 2
    ([1, 1, 1], [1], [5], [True], 2, 19),  # compute-bound: 1 + 3 * (1 + 5)
    ([2, 2, 2, 2], [0], [10, 1, 1, 1], [True], 2, 17),  # ring-limited: copy 3 waits until 12
    ([2, 2, 2, 2], [0], [10, 1, 1, 1], [True], 3, 15),
    ([4, 4, 4], [1], [2], [True], 1, 21),  # no overlap: 3 * (4 + 1 + 2)
    ([3, 0, 3], [0], [1], [True, False, True], 2, 7),  # resident tile runs during copy 2
])
def test_simulator_matches_hand_timelines(transfer, decode, compute, uses_slot, slots, expected):
    step = bench.simulate_timeline(transfer, decode, compute, uses_slot, slots)
    assert step.tolist() == [expected]


def test_simulator_is_monotone_in_bandwidth_and_decode_cost():
    rng = np.random.default_rng(11)
    transfer, decode, compute = rng.uniform(0, 1, (3, 200, 30))
    slots = rng.integers(1, 5, 200)
    base, fast, slow = (
        bench.simulate_timeline(transfer * a, decode * b, compute, [True], slots)
        for a, b in ((1, 1), (0.5, 1), (1, 1.5))
    )
    assert (fast <= base).all() and (base <= slow).all()


@pytest.fixture(scope="module")
def report() -> bench.SotaReport:
    return bench.run_sota_comparison()


def test_bench_contract_reports_every_cell(report):
    expected = {
        (m.name, g.name, w.name, codec, policy)
        for m, g, codec, policy in itertools.product(
            catalog.build_model_catalog(), catalog.build_gpu_catalog(), CodecMode, bench.PolicyId
        )
        for w in catalog.build_workload_grid(m)
    }
    keys = [(r.model, r.gpu, r.workload, r.codec, r.policy) for r in report.rows]
    assert len(keys) == len(set(keys)) and set(keys) == expected
    for row in report.rows:
        assert row.evidence_kind == "MODELED" and row.provenance
        assert row.exactness_claim == oracle.CODECS[row.codec].exactness_claim
        assert row.step_time_s == row.equal_budget.step_time_s > 0
        assert row.native_budget.step_time_s > 0 and row.equal_budget.fits_budget
        speedup, limit = row.equal_budget.speedup, row.target_peak_vram_bytes or math.inf
        assert row.target_met is (speedup >= row.target_speedup and row.peak_vram_bytes <= limit)


def test_unfavourable_and_compute_bound_cells_are_kept(report):
    compared = [r for r in report.rows if r.policy is not STREAMER]
    near_one = [r for r in compared if abs(r.equal_budget.speedup - 1.0) < 0.02]
    assert near_one and not any(r.target_met for r in near_one)
    assert any(r.equal_budget.speedup < 1.0 for r in compared)


def test_peak_vram_equals_independent_sum(report):
    for row in report.rows:
        for b in (row.equal_budget, row.native_budget, row.matched_equal_budget):
            assert b.peak_vram_bytes == (
                b.ring_slab_bytes + b.staging_slab_bytes + b.resident_tensor_bytes
                + b.activation_bytes
            )
    # First cell: Flux.2, 512x512, lossless. Double blocks split into 4 tiles and
    # single blocks into 2 of the same size.
    row = report.rows[0]
    assert (row.codec, row.policy) == (CodecMode.LOSSLESS_BF16, STREAMER)
    tile_params = 13 * 6144**2 // 2
    slots, held = row.equal_budget.ring_slots, row.equal_budget.resident_blocks
    blocks = [26 * 6144**2] * 8 + [13 * 6144**2] * 48
    kept = sum(p for i, p in enumerate(blocks) if (i + 1) * held // 56 > i * held // 56)
    expected = (
        slots * tile_params * 2 + slots * math.ceil(tile_params * 11 / 8)
        + 593_000_000 * 2 + math.ceil(kept * 11 / 8) + 10 * (1024 + 512) * 6144 * 2
    )
    assert row.peak_vram_bytes == expected <= 8 * 10**9


def test_comparators_are_pinned_overlapped_and_monotone():
    for spec in bench.POLICIES:
        assert spec.host_bandwidth_fraction == 1.0 and min(spec.ring_slots) >= 2
    model, gpu = catalog.build_model_catalog()[1], catalog.build_gpu_catalog()[2]
    doubled = dataclasses.replace(gpu, h2d_bytes_per_s=2 * gpu.h2d_bytes_per_s)
    assumed = catalog.build_assumed_parameters()
    slow_rate = catalog.AssumedRange(0.05, 0.05, 0.05)
    slow_decode = dataclasses.replace(
        assumed, lossless_decode_fraction=slow_rate, packed_decode_fraction=slow_rate
    )
    workload = catalog.build_workload_grid(model)[0]
    for codec in CodecMode:
        base, fast, slow = (
            bench.evaluate_policies(model, card, workload, codec, params)
            for card, params in ((gpu, assumed), (doubled, assumed), (gpu, slow_decode))
        )
        for key, outcome in base.items():
            assert fast[key].step_time_s <= outcome.step_time_s <= slow[key].step_time_s


def test_stored_report_is_deterministic_canonical_json(report, tmp_path):
    path = tmp_path / "report.json"
    report.write(path)
    text = path.read_text(encoding="utf-8")
    assert bench.run_sota_comparison().canonical_json() == text
    parsed = json.loads(text)
    assert parsed["evidence_kind"] == "MODELED" and "not measured" in parsed["disclaimer"]
    assert len(parsed["rows"]) == len(report.rows)


def test_public_exports_resolve():
    assert all(hasattr(package, name) for name in package.__all__)
