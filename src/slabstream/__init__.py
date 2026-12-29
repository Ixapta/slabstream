__version__ = "0.1.0"

import slabstream.bench_contract as bench_contract
import slabstream.cli as cli
import slabstream.cuda_build_gate as cuda_build_gate
import slabstream.dit_catalog as dit_catalog
import slabstream.dropin_adapters as dropin_adapters
import slabstream.slab_abi_bridge as slab_abi_bridge
import slabstream.slab_oracle as slab_oracle
import slabstream.wan_prefetcher as wan_prefetcher
from slabstream.bench_contract import run_sota_comparison, simulate_timeline
from slabstream.cuda_build_gate import (
    build_host_library, compile_cuda_kernels, parse_ptxas_report, run_sanitizer_selftest,
)
from slabstream.dit_catalog import (
    build_gpu_catalog, build_model_catalog, summarize_footprint,
)
from slabstream.dropin_adapters import (
    ScheduleConfigError, StreamScheduleConfig, plan_comfyui_hooks, plan_diffusers_hooks,
    validate_schedule_config,
)
from slabstream.slab_abi_bridge import (
    load_native_engine, verify_address_invariance, verify_native_parity,
)
from slabstream.slab_oracle import (
    CodecMode, SlabFormatError, SlabRing, decode_bf16_lossless, decode_packed4,
    encode_bf16_lossless, encode_packed4, reference_block_forward, verify_forward_parity,
)
from slabstream.wan_prefetcher import (
    compute_boundary_step, plan_expert_prefetch, simulate_handoff,
)

__all__ = [
    "CodecMode", "ScheduleConfigError", "SlabFormatError", "SlabRing", "StreamScheduleConfig",
    "__version__", "bench_contract", "build_gpu_catalog", "build_host_library",
    "build_model_catalog", "cli", "compile_cuda_kernels", "compute_boundary_step",
    "cuda_build_gate", "decode_bf16_lossless", "decode_packed4", "dit_catalog",
    "dropin_adapters", "encode_bf16_lossless", "encode_packed4", "load_native_engine",
    "parse_ptxas_report", "plan_comfyui_hooks", "plan_diffusers_hooks", "plan_expert_prefetch",
    "reference_block_forward", "run_sanitizer_selftest", "run_sota_comparison",
    "simulate_handoff", "simulate_timeline", "slab_abi_bridge", "slab_oracle",
    "summarize_footprint", "validate_schedule_config", "verify_address_invariance",
    "verify_forward_parity", "verify_native_parity", "wan_prefetcher",
]

from slabstream import mixed_dtype_slab, v5_native_bridge
from slabstream.mixed_dtype_slab import (
    discover_model_stages, pack_mixed_block_layout, partition_micro_slabs,
    unpack_mixed_block_layout,
)
from slabstream.v5_native_bridge import (
    build_v5_cuda_library, build_v5_host_library, compile_v5_cuda_engine, load_v5_engine,
    v5_cuda_build_argv,
)

__all__ += [
    "build_v5_cuda_library", "v5_cuda_build_argv",
    "build_v5_host_library", "compile_v5_cuda_engine", "discover_model_stages", "load_v5_engine",
    "mixed_dtype_slab", "pack_mixed_block_layout", "partition_micro_slabs",
    "unpack_mixed_block_layout", "v5_native_bridge",
]

from slabstream import slabstream_runtime
from slabstream.slabstream_runtime import (
    ExecutionBackend, LifecycleState, ResidencyStrategy, SlabStreamConfig, SlabStreamError,
    SlabStreamHandle, apply_slabstream_offload, remove_slabstream_offload, select_compression_mode,
)

__all__ += [
    "ExecutionBackend", "LifecycleState", "ResidencyStrategy", "SlabStreamConfig",
    "SlabStreamError", "SlabStreamHandle", "apply_slabstream_offload",
    "remove_slabstream_offload", "select_compression_mode", "slabstream_runtime",
]

from . import oss_release_gate
from .oss_release_gate import (
    BenchmarkMode, L4BenchmarkRow, L4ReferenceMetrics, MetricEvidence, RegressionChecks,
    RegressionReport, RegressionVerdict, canonical_json, evaluate_regression_checks,
    l4_reference_metrics, verify_package_regression,
)

__all__ += [
    "BenchmarkMode", "L4BenchmarkRow", "L4ReferenceMetrics", "MetricEvidence",
    "RegressionChecks", "RegressionReport", "RegressionVerdict", "canonical_json",
    "evaluate_regression_checks", "l4_reference_metrics", "oss_release_gate",
    "verify_package_regression",
]
