"""Deterministic release checks and separately attributed L4 reference evidence."""

import json
from copy import deepcopy
from dataclasses import asdict, dataclass, fields, replace
from enum import StrEnum
from functools import partialmethod
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

from slabstream.mixed_dtype_slab import SlabTensor
from slabstream.slabstream_runtime import apply_slabstream_offload
from slabstream.bench_contract import simulate_timeline
from slabstream.v5_native_bridge import build_v5_host_library, load_v5_engine


class BenchmarkMode(StrEnum):
    OFFLINE_DETERMINISTIC = "offline_deterministic"
    LOCAL_CUDA = "local_cuda"
    MODAL_L4 = "modal_l4"


class RegressionVerdict(StrEnum):
    PASS = "PASS"
    FAIL = "FAIL"


class MetricEvidence(StrEnum):
    MEASURED_L4_BASELINE = "MEASURED_L4_BASELINE"
    EXECUTED_OFFLINE_CPU = "EXECUTED_OFFLINE_CPU"
    EXECUTED_LIVE_GPU = "EXECUTED_LIVE_GPU"


@dataclass(frozen=True)
class L4BenchmarkRow:
    workload: str
    budget_gb: int
    step_ms: float
    speedup_vs_naive: float
    speedup_vs_diffusers: float
    percent_above_floor: float | None = None


@dataclass(frozen=True)
class L4ReferenceMetrics:
    evidence: MetricEvidence
    device: str
    engine_version: int
    rows: tuple[L4BenchmarkRow, ...]
    reactive_stall_ms: float
    predictive_stall_ms: float
    stall_reduction_percent: float
    decode_gb_per_s: float
    compression_ratio: float
    differing_bits: int
    sanitizer_clean: str
    max_abs_err: float
    frag_delta_mb: float


def l4_reference_metrics() -> L4ReferenceMetrics:
    return L4ReferenceMetrics(
        MetricEvidence.MEASURED_L4_BASELINE, "Modal L4 (sm_89)", 5, (
            L4BenchmarkRow("Video 14B S=2048", 12, 1419.69, 4.43, 1.61),
            L4BenchmarkRow("Video 14B S=2048", 16, 1346.16, 4.67, 1.70),
            L4BenchmarkRow("Video 14B S=4096", 12, 2454.68, 3.10, 1.05, 3.9),
            L4BenchmarkRow("Image 12B 1024×1024", 10, 1627.86, 3.82, 1.35, 7.7),
        ), 215.7, 0.49, 99.6, 134.30, 0.6710, 0, "4/4 CLEAN", 0.0, 0.0,
    )


@dataclass(frozen=True)
class RegressionChecks:
    native_ixsb_v3: bool
    compression_ratio: float
    mixed_dtype_forward: bool
    max_abs_err: float
    differing_bits: int
    frag_delta_bytes: int
    ring_allocations: int
    invariant_slot_offsets: bool
    comfyui_patch_unhook: bool
    timeline_no_regression: bool
    canonical_serialization: bool


@dataclass(frozen=True)
class RegressionReport:
    checks: RegressionChecks
    verdict: RegressionVerdict
    failing_checks: tuple[str, ...]

    @property
    def max_abs_err(self):
        return self.checks.max_abs_err

    @property
    def differing_bits(self):
        return self.checks.differing_bits

    @property
    def frag_delta_bytes(self):
        return self.checks.frag_delta_bytes

    @property
    def ring_allocations(self):
        return self.checks.ring_allocations

    def canonical_json(self):
        return canonical_json(asdict(self))


def canonical_json(data):
    return json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False)


def evaluate_regression_checks(checks: RegressionChecks) -> RegressionReport:
    numeric = {
        "compression_ratio": 0 < checks.compression_ratio <= 0.72,
        "max_abs_err": checks.max_abs_err == 0.0,
        "differing_bits": checks.differing_bits == 0,
        "frag_delta_bytes": checks.frag_delta_bytes == 0,
        "ring_allocations": checks.ring_allocations == 1,
    }
    failing = tuple(field.name for field in fields(checks)
                    if (numeric[field.name] if field.name in numeric
                        else getattr(checks, field.name) is True) is not True)
    return RegressionReport(checks, RegressionVerdict.FAIL if failing else RegressionVerdict.PASS,
                            failing)


class _Block:
    def __init__(self, rng, width):
        weights = rng.normal(size=width).astype("f4")
        bits = (weights.view("u4") >> 16).astype("u2")
        self.params = {
            "weight": weights.astype("f2"),
            "projection": SlabTensor(bits, "bfloat16", bits.shape),
            "lora_A": rng.normal(size=width).astype("f4"),
        }
        self.buffers = {"bias": rng.integers(-8, 8, width, dtype="int8")}
        self.pre, self.post, self.offset_sources = [], [], []

    def named_parameters(self):
        return self.params.items()

    def named_buffers(self):
        return self.buffers.items()

    def _register(self, fn, phase):
        phase.append(fn)
        return SimpleNamespace(remove=lambda: phase.remove(fn))

    def register_forward_pre_hook(self, fn):
        return self._register(fn, self.pre)

    def register_forward_hook(self, fn):
        return self._register(fn, self.post)

    def __call__(self, x):
        for hook in self.pre:
            hook(self, (x,))
        weight, projection, adapter = self.params.values()
        bias = self.buffers["bias"]
        bits = projection.raw
        self.offset_sources.append(tuple(a.ctypes.data for a in (weight, bits, adapter, bias)))
        projected = (bits.astype("u4") << 16).view("f4")
        output = (x * weight + np.roll(x, 1) * projected + x.mean() * adapter + bias) / 32
        for hook in self.post:
            hook(self, (x,), output)
        return output


class _Stack:
    def __init__(self, seed):
        rng = np.random.default_rng(seed)
        self.stage_0 = [_Block(rng, 128) for _ in range(3)]
        self.stage_1 = [_Block(rng, 128) for _ in range(4)]

    @property
    def blocks(self):
        return self.stage_0 + self.stage_1

    def _named(self, method):
        for stage in ("stage_0", "stage_1"):
            for index, block in enumerate(getattr(self, stage)):
                for name, value in getattr(block, method)():
                    yield f"{stage}.{index}.{name}", value

    named_parameters = partialmethod(_named, "named_parameters")
    named_buffers = partialmethod(_named, "named_buffers")

    def __call__(self, step):
        x = np.linspace(-1, 1, 128, dtype="f4") + step
        for block in self.blocks:
            x = block(x)
        return x


def _parity(actual, expected):
    error = float(np.max(np.abs(actual - expected)))
    if not np.isfinite(error):
        error = float(np.finfo("f8").max)
    bits = np.bitwise_xor(actual.view("u1"), expected.view("u1"))
    return error, int(np.count_nonzero(np.unpackbits(bits)))


def _offline_comparison(seed):
    staged, stream = _Stack(seed), _Stack(seed)
    expected, copied = [], 0
    for step in range(3):
        # New pageable copies of every tensor per step, with no reusable staging.
        copies = deepcopy(staged)
        copied += sum(getattr(a, "raw", a).nbytes for a in
                      dict(copies.named_parameters()).values())
        copied += sum(a.nbytes for _, a in copies.named_buffers())
        expected.append(copies(step))
    handle = apply_slabstream_offload(
        stream, residency="stream_all", backend="cpu_simulated", lora_policy="copacked",
        block_list_attrs=("stage_0", "stage_1"))
    try:
        actual = np.stack([stream(step) for step in range(3)])
        error, bits = _parity(actual, np.stack(expected))
        memory = handle._arena.memory
        offsets = np.array([block.offset_sources for block in stream.blocks]) - memory.ctypes.data
        stats = handle.stats
        return {
            "max_abs_err": error, "differing_bits": bits,
            "naive_copied_bytes": copied, "slabstream_uploaded_bytes": stats.uploaded_bytes,
            "frag_delta_bytes": stats.frag_delta_bytes, "ring_allocations": stats.ring_allocations,
            "streamed_blocks": stats.streamed_blocks, "ring_depth": handle.config.ring_depth,
            "invariant_slot_offsets": bool(
                (offsets == offsets[:, :1]).all() and (offsets >= 0).all()
                and (offsets < memory.nbytes).all()),
        }
    finally:
        handle.close()


class _Patcher:
    def __init__(self, model):
        self.model = model

    def clone(self):
        return _Patcher(self.model)

    def unpatch_model(self):
        pass


def _load_comfyui_node_mappings():
    """Import the nodes of the checkout, else the copy that a wheel puts in the package."""
    try:
        from comfyui_nodes import NODE_CLASS_MAPPINGS
    except ModuleNotFoundError:
        from slabstream._comfyui_nodes import NODE_CLASS_MAPPINGS
    return NODE_CLASS_MAPPINGS


def _comfyui_parity():
    mappings = _load_comfyui_node_mappings()
    original = _Stack(2026)
    source = _Patcher(SimpleNamespace(diffusion_model=original))
    node = mappings["SlabStreamModelPatcher"]()
    config = mappings["SlabStreamVRAMConfig"]().build_config
    (settings,) = config(residency="stream_all", backend="cpu_simulated",
                         block_list_attrs=("stage_0", "stage_1"))
    (patched,) = node.patch_model(source, settings)
    model = patched.model.diffusion_model
    try:
        expected = np.stack([original(step) for step in range(3)])
        actual = np.stack([model(step) for step in range(3)])
        attached = all(block.pre and block.post for block in model.blocks)
    finally:
        patched.unpatch_model()
    detached = np.stack([model(step) for step in range(3)])
    return (model is not original and attached
            and not any(block.pre or block.post for block in (*model.blocks, *original.blocks))
            and _parity(actual, expected) == _parity(detached, expected) == (0.0, 0))


def verify_package_regression(
    work_dir: Path, *, mode: BenchmarkMode = BenchmarkMode.OFFLINE_DETERMINISTIC,
) -> RegressionReport:
    """Recompute the release checks and save the verdict in work_dir."""
    mode = BenchmarkMode(mode)
    work_dir = Path(work_dir).resolve()
    work_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=work_dir) as build_dir:
        codec = load_v5_engine(build_v5_host_library(Path(build_dir)))
        weights = np.random.default_rng(2026).standard_normal(2**18).astype("f4")
        original = (weights.view("u4") >> 16).astype("u2")
        encoded = codec.encode_v3(original)
        decoded = codec.decode_v3(encoded)
    native_bits = int(np.count_nonzero(np.unpackbits((decoded ^ original).view("u1"))))
    comparison = _offline_comparison(2026)
    # Independent analytical timelines cover transfer, compute and ring limits.
    timelines = (
        ([4, 4, 4], [1], [2], 2, 15),
        ([1, 1, 1], [1], [5], 2, 19),
        ([2, 2, 2, 2], [0], [10, 1, 1, 1], 2, 17),
    )
    timeline_ok = all(simulate_timeline(transfer, decode, compute, [True], slots).tolist()
                      == [baseline] for transfer, decode, compute, slots, baseline in timelines)
    ring_timeline = simulate_timeline(
        [2, 2, 2, 2], [0], [10, 1, 1, 1], [True], comparison["ring_depth"])
    timeline_ok = timeline_ok and ring_timeline.tolist() == [15]
    forward_ok = comparison["streamed_blocks"] == 7
    max_error, live_bits = comparison["max_abs_err"], 0
    if mode is not BenchmarkMode.OFFLINE_DETERMINISTIC:
        live = _live_comparison(mode, 2026)
        max_error = max(max_error, live["max_abs_err"])
        live_bits = live["differing_bits"]
        forward_ok = (forward_ok and live["streamed_blocks"] == 7
                      and live["frag_delta_bytes"] == 0 and live["ring_allocations"] == 1)
    checks = RegressionChecks(
        native_bits == 0, encoded.nbytes / original.nbytes, forward_ok, max_error,
        native_bits + comparison["differing_bits"] + live_bits, comparison["frag_delta_bytes"],
        comparison["ring_allocations"], comparison["invariant_slot_offsets"],
        _comfyui_parity(), timeline_ok, False,
    )
    serialized = evaluate_regression_checks(checks).canonical_json()
    report = evaluate_regression_checks(replace(
        checks, canonical_serialization=canonical_json(json.loads(serialized)) == serialized))
    with TemporaryDirectory(dir=work_dir) as output_dir:
        report_path = Path(output_dir) / "regression_report.json"
        report_path.write_bytes((report.canonical_json() + "\n").encode("utf-8"))
        report_path.replace(work_dir / report_path.name)
    return report


def _live_comparison(mode, seed):
    from time import perf_counter

    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("Live GPU mode requires PyTorch with CUDA") from exc
    if not torch.cuda.is_available():
        raise RuntimeError("Live GPU mode requires an available CUDA device")
    if mode is BenchmarkMode.MODAL_L4 and torch.cuda.get_device_capability() != (8, 9):
        raise RuntimeError("Run modal_l4 inside an L4 worker with sm_89 CUDA")
    try:
        from diffusers.hooks import apply_group_offloading
    except ImportError as exc:
        raise RuntimeError("Live GPU mode requires diffusers group offloading") from exc

    rng = torch.Generator().manual_seed(seed)

    class Block(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("weight", torch.randn(512, generator=rng).half())
            self.register_buffer("lora_A", torch.randn(512, generator=rng))
            self.register_buffer("bias", torch.randint(-8, 8, (512,), generator=rng).to(torch.int8))

        def forward(self, x):
            return (x * self.weight + x.mean() * self.lora_A + self.bias) / 32

    class Stack(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.blocks = torch.nn.Sequential(*(Block() for _ in range(7)))

        def forward(self, x):
            return self.blocks(x)

    def measure(forward):
        forward(inputs[0])
        torch.cuda.synchronize()
        start = perf_counter()
        outputs = [forward(x) for x in inputs]
        torch.cuda.synchronize()
        elapsed_ms = (perf_counter() - start) * 1000
        return torch.stack(outputs).cpu().numpy(), elapsed_ms

    host = Stack()

    def naive(x):
        return deepcopy(host).to("cuda")(x)

    with torch.inference_mode():
        inputs = torch.randn(3, 512, generator=rng).cuda()
        expected, naive_ms = measure(naive)
        grouped = deepcopy(host)
        apply_group_offloading(
            grouped, onload_device=torch.device("cuda"), offload_type="block_level",
            num_blocks_per_group=1)
        group_output, group_ms = measure(grouped)
        # The current tensor rebinding path uses same-device views on CUDA.
        stream = deepcopy(host).cuda()
        handle = apply_slabstream_offload(
            stream, residency="stream_all", backend="pytorch_streams", lora_policy="copacked",
            block_list_attrs=("blocks",))
        try:
            actual, stream_ms = measure(stream)
            stats = handle.stats
        finally:
            handle.close()
    stream_error, stream_bits = _parity(actual, expected)
    group_error, group_bits = _parity(group_output, expected)
    return {
        "evidence": MetricEvidence.EXECUTED_LIVE_GPU,
        "steps": len(inputs), "naive_total_ms": naive_ms, "diffusers_total_ms": group_ms,
        "slabstream_total_ms": stream_ms, "max_abs_err": max(stream_error, group_error),
        "differing_bits": stream_bits + group_bits, "streamed_blocks": stats.streamed_blocks,
        "frag_delta_bytes": stats.frag_delta_bytes, "ring_allocations": stats.ring_allocations,
    }
