"""Catalog of 2026 diffusion transformers, GPUs, workloads and assumed ranges.

Every group of numbers names its provenance: DERIVED_FROM_DIMS follows from a
block formula, BRIEF_DECLARED repeats a figure from the project brief, PUBLIC_SPEC
is a vendor specification and ASSUMED is a modelling choice.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

GB = 10**9
GIB = 2**30
BF16_BITS = 16.0
PACKED4_BITS = 4.25


class ProvenanceKind(StrEnum):
    DERIVED_FROM_DIMS = "derived_from_dims"
    BRIEF_DECLARED = "brief_declared"
    PUBLIC_SPEC = "public_spec"
    ASSUMED = "assumed"


_DERIVED = ProvenanceKind.DERIVED_FROM_DIMS
_BRIEF = ProvenanceKind.BRIEF_DECLARED
_PUBLIC = ProvenanceKind.PUBLIC_SPEC
_ASSUMED = ProvenanceKind.ASSUMED


@dataclass(frozen=True)
class ParamFormula:
    """square * d * d + cross * d * ffn + constant."""

    square: int
    cross: int = 0
    constant: int = 0

    def evaluate(self, width: int, ffn: int) -> int:
        return self.square * width * width + self.cross * width * ffn + self.constant


@dataclass(frozen=True)
class BlockGroup:
    """Identical blocks: stored parameters and the parameters one token passes."""

    name: str
    count: int
    stored: ParamFormula
    per_token: ParamFormula
    stored_provenance: ProvenanceKind = _DERIVED
    per_token_provenance: ProvenanceKind = _DERIVED


@dataclass(frozen=True)
class ExpertBoundary:
    task: str
    normalized_timestep: float
    provenance: ProvenanceKind


@dataclass(frozen=True)
class Workload:
    name: str
    latent_tokens: int
    provenance: ProvenanceKind


@dataclass(frozen=True)
class ModelSpec:
    name: str
    declared_params: int
    width: int
    ffn_width: int
    heads: int
    groups: tuple[BlockGroup, ...]
    joint_text_tokens: int
    guidance_passes: int
    non_block_params: int
    declared_provenance: ProvenanceKind = _BRIEF
    width_provenance: ProvenanceKind = _BRIEF
    ffn_heads_provenance: ProvenanceKind = _ASSUMED
    runtime_provenance: ProvenanceKind = _ASSUMED
    experts: int = 1
    boundaries: tuple[ExpertBoundary, ...] = ()
    video_workloads: tuple[Workload, ...] = ()

    def _per_block(self, formula: str) -> tuple[int, ...]:
        return tuple(
            getattr(group, formula).evaluate(self.width, self.ffn_width)
            for group in self.groups
            for _ in range(group.count)
        )

    @property
    def block_params(self) -> tuple[int, ...]:
        """Stored parameters of each block of one expert, in execution order."""
        return self._per_block("stored")

    @property
    def block_token_params(self) -> tuple[int, ...]:
        return self._per_block("per_token")


@dataclass(frozen=True)
class GpuProfile:
    name: str
    architecture: str
    vram_bytes: int
    pcie_generation: int
    h2d_bytes_per_s: float
    fp16_flops: float
    memory_bytes_per_s: float
    provenance: ProvenanceKind = _PUBLIC


@dataclass(frozen=True)
class AssumedRange:
    nominal: float
    low: float
    high: float
    provenance: ProvenanceKind = _ASSUMED


@dataclass(frozen=True)
class AssumedParameters:
    """Everything the timeline model guesses, with sweep bounds."""

    h2d_scale: AssumedRange
    compute_utilization: AssumedRange
    lossless_decode_fraction: AssumedRange
    packed_decode_fraction: AssumedRange
    allocator_overhead_s: AssumedRange
    activation_multiplier: AssumedRange
    lossless_bits_per_weight: AssumedRange


@dataclass(frozen=True)
class FootprintSummary:
    model: str
    block_params_per_expert: int
    bf16_bytes_per_expert: int
    packed4_bytes_per_expert: int


def build_model_catalog() -> tuple[ModelSpec, ...]:
    """Return every model; per-token formulas count only layers a token visits.

    Dual-stream blocks store separate weights for image and text, so one token
    passes half of them. Modulation weights are stored but not applied per token,
    and cross-attention key/value projections act on text only.
    """
    single = ParamFormula(13)
    ltx_block = ParamFormula(0, 0, 22 * 10**9 // 48)
    return (
        ModelSpec(
            name="Flux.2 [dev] 32B", declared_params=32 * 10**9,
            width=6144, ffn_width=18432, heads=48,
            groups=(
                BlockGroup("double_stream", 8, ParamFormula(26), single),
                BlockGroup("single_stream", 48, single, single),
            ),
            joint_text_tokens=512, guidance_passes=1, non_block_params=593_000_000,
        ),
        ModelSpec(
            name="Wan 2.2 A14B-MoE", declared_params=14 * 10**9,
            width=5120, ffn_width=13824, heads=40, ffn_heads_provenance=_BRIEF,
            groups=(BlockGroup("expert_block", 40, ParamFormula(8, 2), ParamFormula(6, 2)),),
            joint_text_tokens=0, guidance_passes=2, non_block_params=240_000_000, experts=2,
            boundaries=(ExpertBoundary("T2V", 0.875, _BRIEF), ExpertBoundary("I2V", 0.900, _BRIEF)),
            video_workloads=(
                Workload("832x480x81f", 21 * 30 * 52, _ASSUMED),
                Workload("1280x720x81f", 21 * 45 * 80, _ASSUMED),
            ),
        ),
        ModelSpec(
            name="AlibabaMMDiT-Image 2.1", declared_params=20 * 10**9,
            width=3072, ffn_width=12288, heads=24,
            groups=(BlockGroup("dual_stream", 60, ParamFormula(24 + 12), ParamFormula(12)),),
            joint_text_tokens=512, guidance_passes=2, non_block_params=40_000_000,
        ),
        ModelSpec(
            # The brief gives only the total and the block count. Width, ffn and
            # heads are assumed, and all weights are attributed to the blocks.
            name="LTX-2.5 22B", declared_params=22 * 10**9,
            width=4096, ffn_width=16384, heads=32, width_provenance=_ASSUMED,
            groups=(BlockGroup("av_block", 48, ltx_block, ltx_block, _BRIEF, _ASSUMED),),
            joint_text_tokens=0, guidance_passes=2, non_block_params=0,
            video_workloads=(
                Workload("1280x704x121f", 16 * 22 * 40, _ASSUMED),
                Workload("1920x1088x121f", 16 * 34 * 60, _ASSUMED),
            ),
        ),
    )


def build_gpu_catalog() -> tuple[GpuProfile, ...]:
    """Return the consumer cards; H2D is usable x16 bandwidth, FP16 is non-sparse."""
    return (
        GpuProfile("RTX 3060 12GB", "sm_86", 12 * GIB, 4, 25e9, 51e12, 360e9),
        GpuProfile("RTX 3090 24GB", "sm_86", 24 * GIB, 4, 25e9, 142e12, 936e9),
        GpuProfile("RTX 4090 24GB", "sm_89", 24 * GIB, 4, 25e9, 330e12, 1008e9),
        GpuProfile("RTX 5090 32GB", "sm_120", 32 * GIB, 5, 52e9, 419e12, 1792e9),
    )


def build_workload_grid(model: ModelSpec) -> tuple[Workload, ...]:
    """Image grid for every model (16 pixels per token side) plus its video sizes."""
    sides = (512, 768, 1024, 1536)
    images = tuple(Workload(f"{side}x{side}", (side // 16) ** 2, _DERIVED) for side in sides)
    return images + model.video_workloads


def build_assumed_parameters() -> AssumedParameters:
    """Return nominal values and sweep bounds.

    Decode rates are decoded BF16 bytes per second as a fraction of card memory
    bandwidth, utilization is a fraction of the FP16 peak and allocator overhead is
    per transfer. Activations take multiplier * tokens * width * 2 bytes.
    """
    return AssumedParameters(
        h2d_scale=AssumedRange(1.0, 0.8, 1.1),
        compute_utilization=AssumedRange(0.45, 0.30, 0.65),
        lossless_decode_fraction=AssumedRange(0.12, 0.06, 0.20),
        packed_decode_fraction=AssumedRange(0.40, 0.20, 0.60),
        allocator_overhead_s=AssumedRange(2e-4, 0.0, 1e-3),
        activation_multiplier=AssumedRange(10.0, 6.0, 16.0),
        lossless_bits_per_weight=AssumedRange(11.0, 10.6, 12.0),
    )


def summarize_footprint(model: ModelSpec) -> FootprintSummary:
    """Compute block weight footprints; packed size excludes the fixed headers."""
    params = sum(model.block_params)
    return FootprintSummary(
        model.name, params, int(params * BF16_BITS / 8), int(params * PACKED4_BITS / 8),
    )
