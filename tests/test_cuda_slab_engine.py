from pathlib import Path

import numpy as np
import pytest

import slabstream.cuda_build_gate as gate
import slabstream.slab_abi_bridge as bridge
import slabstream.wan_prefetcher as prefetch
from slabstream.slab_oracle import (
    CodecMode, SlabFormatError, decode_bf16_lossless, decode_packed4, decode_slab,
    encode_bf16_lossless, encode_packed4, encode_slab, fp32_to_bf16, parse_header,
)

Engine = bridge.NativeEngine
PASS, FAIL = gate.Verdict.PASS, gate.Verdict.FAIL
ALL_PATTERNS = np.arange(65536, dtype=np.uint16)
VARIANTS = (("sm_86", "sm86"), ("sm_89", "sm89_sm120"), ("sm_120", "sm89_sm120"))
KERNELS = {(architecture, f"ixs_{variant}_{codec}_unpack")
           for architecture, variant in VARIANTS for codec in ("bf16", "packed4")}
REPORT = """\
ptxas info    : Compiling entry function 'first' for 'sm_86'
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 30 registers, used 1 barriers, 460 bytes smem, 360 bytes cmem[0]
ptxas info    : Compiling entry function 'second' for 'sm_86'
ptxas info    : Used 18 registers, used 0 barriers
"""
TIMESTEPS = [1.0, 0.97, 0.94, 0.9, 0.88, 0.6, 0.3]


def weights(count: int, seed: int = 7) -> np.ndarray:
    return fp32_to_bf16(np.random.default_rng(seed).normal(0, 0.02, count).astype(np.float32))


@pytest.fixture(scope="module")
def engine(tmp_path_factory: pytest.TempPathFactory) -> Engine:
    return bridge.load_native_engine(gate.build_host_library(tmp_path_factory.mktemp("host")))


def test_abi_report(engine: Engine) -> None:
    assert (engine.abi_version, engine.struct_sizes) == (1, (64, 72, 460, 80, 112, 32, 56))
    payload, job = encode_bf16_lossless(weights(64)), bridge.Bf16Unpack()
    assert engine.library.ixs_describe(payload, len(payload), 1 << 40, bridge.CanonicalTables(),
                                       job, bridge.Packed4Unpack()) == 0
    assert job.stream_address == (1 << 40) + parse_header(payload).sections[2]
    with pytest.raises(gate.BuildGateError, match="inside the repository"):
        gate.build_host_library(gate.NATIVE_ROOT / "build")


def test_sanitizer_selftest(tmp_path: Path) -> None:
    result = gate.run_sanitizer_selftest(tmp_path)
    assert (result.verdict, result.returncode) == (PASS, 0), result
    assert "ERROR: AddressSanitizer" not in result.stderr and "runtime error:" not in result.stderr
    assert " failures=0 " in result.stdout
    assert result.arena_allocations == result.arena_releases == 3
    assert "LeakSanitizer is disabled" in result.leak_check and "ptrace" in result.leak_check


@pytest.mark.parametrize("bits", [
    ALL_PATTERNS, np.random.default_rng(3).permutation(ALL_PATTERNS), weights(2**20 + 77),
    np.full(300, 0x3F80, np.uint16), *map(weights, (1, 127, 129, 4095, 4097)),
])
def test_lossless_parity(engine: Engine, bits: np.ndarray) -> None:
    payload = encode_bf16_lossless(bits)
    native = engine.decode(payload)
    assert np.array_equal(native, decode_bf16_lossless(payload)) and np.array_equal(native, bits)
    assert bridge.verify_native_parity(payload, native) == bridge.ParityReport(bits.size, 0)
    native[-1] ^= 1 << 9
    assert bridge.verify_native_parity(payload, native).differing_bits == 1


@pytest.mark.parametrize("mode", [CodecMode.PACKED_NF4, CodecMode.PACKED_INT4])
def test_packed_parity(engine: Engine, mode: CodecMode) -> None:
    finite = ALL_PATTERNS[(ALL_PATTERNS & 0x7F80) != 0x7F80]
    mixed = np.random.default_rng(5).permutation(finite)
    for bits in (finite, mixed, np.zeros(65, np.uint16), *map(weights, (1, 131, 2**18))):
        payload = encode_packed4(bits, mode)
        assert engine.pack4(bits, mode) == payload
        assert np.array_equal(engine.decode(payload), decode_packed4(payload))
    with pytest.raises(bridge.SlabAbiError, match="VALUE"):
        engine.pack4(ALL_PATTERNS, mode)


@pytest.mark.parametrize("mode", list(CodecMode))
def test_damaged_payloads_match_the_oracle(engine: Engine, mode: CodecMode) -> None:
    payload = encode_slab(weights(4225), mode)
    sizes = [*range(400), *range(400, len(payload), 97), len(payload) - 1]
    damaged = [payload[:size] for size in sizes] + [payload + b"\0"]
    masks = np.random.default_rng(11).integers(1, 256, len(payload)).tolist()
    for at in [*range(470), *range(470, len(payload), 41)]:
        damaged.append(payload[:at] + bytes([payload[at] ^ masks[at]]) + payload[at + 1:])
    statuses = []
    for candidate in damaged:
        guarded = np.full(4225 + 64, 0xA5A5, np.uint16)
        slab = guarded[32:-32]
        statuses.append(engine.decode_into(candidate, slab))
        assert (guarded[:32] == 0xA5A5).all() and (guarded[-32:] == 0xA5A5).all()
        if statuses[-1] == bridge.SlabStatus.OK:
            assert np.array_equal(slab, decode_slab(candidate))
        else:
            with pytest.raises(SlabFormatError):
                decode_slab(candidate)
    assert all(statuses[: len(sizes) + 1 + 64])  # truncated, extended or damaged header


@pytest.mark.parametrize("ring_depth", [2, 3, 4])
def test_address_invariance(engine: Engine, ring_depth: int) -> None:
    modes = list(CodecMode)
    payloads = [encode_slab(weights(1000 + k, k), modes[k % 3]) for k in range(40)]
    report = bridge.verify_address_invariance(engine, payloads, ring_depth, steps=3)
    assert len(report.addresses) == 3 * 40 and report.differing_bits == 0
    assert len(set(report.addresses)) == ring_depth
    assert report.allocation_count == report.release_count == 1


def test_illegal_ring_transitions(engine: Engine) -> None:
    native, state = engine.library, bridge.StreamState()
    payload, illegal = encode_bf16_lossless(weights(64)), bridge.SlabStatus.TRANSITION
    assert native.ixs_arena_create(128, 5, state) == bridge.SlabStatus.ARGUMENT
    assert native.ixs_arena_create(128, 2, state) == 0
    legal = {(1, 2), (1, 0), (2, 0), (3, 4), (4, 0)}
    for current in bridge.SlotState:
        for following in range(6):
            state.slot_state[0] = current
            status = native.ixs_ring_transition(state, 0, following)
            assert status == (0 if (current, following) in legal else illegal)
    state.slot_state[0] = bridge.SlotState.IN_USE
    assert native.ixs_ring_acquire(state, bridge.c_uint32(), bridge.c_uint64()) == illegal
    assert native.ixs_ring_decode(state, 0, payload, len(payload)) == illegal
    assert native.ixs_arena_destroy(state) == illegal
    assert native.ixs_ring_transition(state, 0, bridge.SlotState.FREE) == 0
    assert native.ixs_arena_destroy(state) == 0


def test_cuda_build(tmp_path: Path) -> None:
    result = gate.compile_cuda_kernels(tmp_path)
    present = Path("/usr/local/cuda/bin/nvcc").is_file()
    assert (result.toolchain is gate.ToolchainState.PRESENT) == present
    assert result.verdict is (PASS if present else gate.Verdict.NOT_VERIFIED), result
    found = {(record.architecture, record.kernel) for record in result.records}
    assert found == (KERNELS if present else set())
    assert all(record.local_bytes == record.spill_bytes == 0 for record in result.records)
    contract = gate.EvidenceKind.DESIGN_CONTRACT
    assert result.gpu_kernel_execution is result.cuda_graph_capture is contract


def test_missing_or_broken_toolchain_never_passes(tmp_path: Path) -> None:
    absent = gate.compile_cuda_kernels(tmp_path, nvcc=tmp_path / "nvcc")
    assert absent == gate.CudaBuildResult(gate.ToolchainState.ABSENT, gate.Verdict.NOT_VERIFIED)
    broken = gate.compile_cuda_kernels(tmp_path, nvcc=Path("/bin/true"))
    assert (broken.verdict, len(broken.failures)) == (FAIL, 6)


def test_ptxas_report_parser() -> None:
    kernels = ("first", "second")
    report = gate.parse_ptxas_report(REPORT, "sm_86", kernels)
    assert report.verdict is PASS
    assert [record.registers for record in report.records] == [30, 18]
    assert report.records[1].raw_line == REPORT.splitlines()[-1]
    used = "Used 18 registers, used 0 barriers"
    warning = "ptxas warning : Registers are spilled to local memory in function 'second'\n"
    for broken in (
        "", REPORT + REPORT, REPORT + warning, REPORT.replace("sm_86", "sm_89"),
        REPORT.replace(used, ""), REPORT.replace(used, f"{used}, 8 bytes spill"),
        REPORT.replace(used, f"{used}, 8 bytes lmem"), REPORT.replace("0 bytes st", "8 bytes st"),
    ):
        assert gate.parse_ptxas_report(broken, "sm_86", kernels).verdict is FAIL


def test_boundary_step() -> None:
    assert prefetch.expert_boundaries() == {"T2V": 0.875, "I2V": 0.900}
    schedule = [1.0, 0.95, 0.9, 0.875, 0.85, 0.4]
    assert prefetch.compute_boundary_step(schedule, 0.875) == 4
    assert prefetch.compute_boundary_step(schedule, 0.900) == 3
    assert prefetch.compute_boundary_step([1.0, 0.9], 0.9) == 2
    assert prefetch.compute_boundary_step([0.8, 0.3], 0.9) == 0
    for invalid in ([], [0.5, 0.6], [1.5, 0.2], [float("nan")]):
        with pytest.raises(ValueError):
            prefetch.compute_boundary_step(invalid, 0.9)


def make_plan(boundary: float, staging_steps: float) -> prefetch.PrefetchPlan:
    return prefetch.plan_expert_prefetch(
        TIMESTEPS, boundary, block_count=40, guidance_passes=2, lookahead=2, step_time_s=2.0,
        staging_bytes=8 * 10**9, staging_bytes_per_s=4e9 / staging_steps,
    )


def test_prefetch_queue() -> None:
    plan = make_plan(0.875, 2.5)
    assert (plan.boundary_step, plan.lead_steps) == (5, 3)
    assert [entry[:4] for entry in plan.queue] == [
        (step, pass_index, "HIGH_NOISE" if timestep >= 0.875 else "LOW_NOISE", block)
        for step, timestep in enumerate(TIMESTEPS) for pass_index in range(2) for block in range(40)
    ]
    early = [entry for entry in plan.queue if entry.issue_step < entry.step]
    assert [(entry.step, entry.block) for entry in early] == [
        (step, block) for step in range(1, 7) for block in range(2)
    ]
    assert [entry.expert for entry in early if entry.issue_step == 4] == ["LOW_NOISE"] * 2


# 80 visits of 25 ms make the 2 s step, whichever of transfer and compute is slower.
@pytest.mark.parametrize("transfer_s, busy_s", [(0.025, 0.01), (0.01, 0.025)])
def test_handoff_stall(transfer_s: float, busy_s: float) -> None:
    predictive, reactive = prefetch.StagingPolicy
    for staging_steps in (0.5, 1.0, 2.5, 3.0):
        plan = make_plan(0.9, staging_steps)
        report = prefetch.simulate_handoff(plan, transfer_s, busy_s, predictive)
        assert report.steady_step_s == pytest.approx(2.0) and report.stall_s == 0.0
        assert prefetch.simulate_handoff(plan, transfer_s, busy_s, reactive).stall_s > 0.0
    # Staging takes 6 s and starts one 2 s step early, so the last block arrives 4 s into
    # the step. It is due after 1 s, at the end of the first pass.
    late = plan._replace(lead_steps=1)
    stall = prefetch.simulate_handoff(late, transfer_s, busy_s, predictive).stall_s
    assert stall == pytest.approx(3.0, abs=0.1)
    with pytest.raises(ValueError, match="no expert handoff"):
        prefetch.simulate_handoff(make_plan(0.1, 1.0), transfer_s, busy_s, predictive)
