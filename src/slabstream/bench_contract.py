"""Timeline model comparing block-offload policies for diffusion transformers.

Every row has evidence kind MODELED and is NOT a measured GPU or PCIe timing.

Timeline rules
* The PCIe lane is serial. A transfer starts at max(previous transfer end, time
  its ring slot becomes free). A step starts with an empty ring.
* The GPU lane is serial and shared: decode and compute both occupy it. A ring
  slot is released when the tile that used it finishes computing.
* Peak VRAM = decoded ring slabs + compressed staging slabs + resident tensors +
  activation working set.

Comparison rules
* Each policy fills spare budget with evenly spread resident blocks and uses its
  fastest configuration that fits.
* The equal budget is 8 GB, raised for a cell when any policy needs more to run.
  With native budgets a comparator may fill the card; the streamer may not.
* PRIMARY comparators move original BF16 weights. MATCHED comparators move the
  same packed 4-bit weights as the streamer, which isolates the streaming method.

Known limits: lossless coding shrinks traffic only by about 64/44 = 1.45x, so it
cannot reach 1.5x over an equally overlapped pinned swap by compression alone, and
when compute exceeds uncompressed transfer time every speedup approaches 1.0x.
No constant is tuned to reach a target.
"""

from __future__ import annotations

import itertools
import json
import math
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from enum import StrEnum
from pathlib import Path

import numpy as np

from slabstream.dit_catalog import (
    BF16_BITS, GB, PACKED4_BITS, AssumedParameters, GpuProfile, ModelSpec, ProvenanceKind, Workload,
    build_assumed_parameters, build_gpu_catalog, build_model_catalog, build_workload_grid,
)
from slabstream.slab_oracle import CODECS, PACKED_CODEBOOKS, CodecMode

EQUAL_BUDGET_BYTES = 8 * GB
WHOLE_BLOCK = 2**62
TILE_BYTES = 512 * 2**20
PINNED = 1.0
DISCLAIMER = "Timeline-model results; not measured GPU or PCIe timings."


class EvidenceKind(StrEnum):
    MODELED = "MODELED"


class PolicyId(StrEnum):
    STATIC_SLAB_STREAMER = "static_slab_async_streamer"
    DIFFUSERS_GROUP_OFFLOAD = "diffusers_group_offload_stream"
    COMFYUI_DYNAMIC_VRAM = "comfyui_dynamic_vram"
    KIJAI_BLOCK_SWAP = "kijai_wan_block_swap"


class TransportFormat(StrEnum):
    RAW_BF16 = "raw_bf16"
    LOSSLESS_BF16 = "lossless_bf16"
    PACKED_4BIT = "packed_4bit"


class WeightBasis(StrEnum):
    PRIMARY = "primary"
    MATCHED = "matched"


class BudgetKind(StrEnum):
    EQUAL = "equal"
    NATIVE = "native"


TransportTable = Mapping[WeightBasis, Mapping[CodecMode, TransportFormat]]


@dataclass(frozen=True)
class PolicySpec:
    """A policy is only these numbers; two or more ring slots overlap copy and compute."""

    policy: PolicyId
    ring_slots: tuple[int, ...]
    max_slab_bytes: tuple[int, ...]
    host_bandwidth_fraction: float
    allocations_per_transfer: int
    transports: TransportTable
    native_vram_fraction: float | None
    target_speedup: float
    target_peak_vram_bytes: int | None = None


_RAW = dict.fromkeys(CodecMode, TransportFormat.RAW_BF16)
_PACKED = dict.fromkeys(PACKED_CODEBOOKS, TransportFormat.PACKED_4BIT)
_ENCODED = {CodecMode.LOSSLESS_BF16: TransportFormat.LOSSLESS_BF16, **_PACKED}
_STREAMER: TransportTable = {basis: _ENCODED for basis in WeightBasis}
_COMPARATOR: TransportTable = {WeightBasis.PRIMARY: _RAW, WeightBasis.MATCHED: {**_RAW, **_PACKED}}

# Comparators get pinned memory, overlap and every documented granularity: whole
# blocks, single or paged layers (modelled as tiles), one or two prefetched blocks.
POLICIES: tuple[PolicySpec, ...] = (
    PolicySpec(
        PolicyId.STATIC_SLAB_STREAMER, (2, 3, 4), (TILE_BYTES,), PINNED, 0, _STREAMER, None,
        1.0, EQUAL_BUDGET_BYTES,
    ),
    PolicySpec(
        PolicyId.DIFFUSERS_GROUP_OFFLOAD, (2,), (WHOLE_BLOCK, TILE_BYTES), PINNED, 1, _COMPARATOR,
        0.92, 3.0,
    ),
    PolicySpec(
        PolicyId.COMFYUI_DYNAMIC_VRAM, (2, 3), (TILE_BYTES,), PINNED, 0, _COMPARATOR, 0.92, 1.5,
    ),
    PolicySpec(
        PolicyId.KIJAI_BLOCK_SWAP, (2, 3), (WHOLE_BLOCK,), PINNED, 1, _COMPARATOR, 0.92, 1.5,
    ),
)


def _require(condition: object, message: str) -> None:
    if not condition:
        raise ValueError(message)


def simulate_timeline(
    transfer_s: np.ndarray, decode_s: np.ndarray, compute_s: np.ndarray, uses_slot: np.ndarray,
    ring_slots: np.ndarray | int,
) -> np.ndarray:
    """Return the step time per draw; inputs broadcast to draws x items.

    ``uses_slot`` is false for resident BF16 tiles, which need neither a transfer
    nor a slab. ``ring_slots`` is one value or one value per draw.
    """
    transfer, decode, compute, slotted = np.broadcast_arrays(
        *(np.atleast_2d(a) for a in (transfer_s, decode_s, compute_s, uses_slot))
    )
    rows, items = transfer.shape
    ring = np.broadcast_to(np.asarray(ring_slots, dtype=np.int64), (rows,))
    _require(items > 0 and (ring >= 1).all(), "a timeline needs items and at least one slot")
    durations = np.stack((transfer, decode, compute))
    _require(np.isfinite(durations).all() and (durations >= 0).all(), "durations must be >= 0")
    slotted = slotted.astype(bool)
    _require((slotted | (transfer == 0)).all(), "a transfer needs a ring slot")

    busy = (decode + compute).T
    transfer, slotted = transfer.T, slotted.T
    row = np.arange(rows)
    slot_free = np.zeros((rows, int(ring.max())))
    used = np.zeros(rows, dtype=np.int64)
    link_end = gpu_end = np.zeros(rows)
    for item in range(items):
        slot = used % ring
        free = slot_free[row, slot]
        link_start = np.where(slotted[item], np.maximum(link_end, free), link_end)
        link_end = link_start + transfer[item]
        gpu_end = np.maximum(link_end, gpu_end) + busy[item]
        slot_free[row, slot] = np.where(slotted[item], gpu_end, free)
        used += slotted[item]
    return gpu_end


@dataclass(frozen=True)
class _Wire:
    transport: TransportFormat
    bits_per_weight: float
    decode_s_per_byte: float


def _wire_costs(assumed: AssumedParameters, gpu: GpuProfile) -> dict[TransportFormat, _Wire]:
    memory = gpu.memory_bytes_per_s
    return {wire.transport: wire for wire in (
        _Wire(TransportFormat.RAW_BF16, BF16_BITS, 0.0),
        _Wire(TransportFormat.LOSSLESS_BF16, assumed.lossless_bits_per_weight.nominal,
              1.0 / (assumed.lossless_decode_fraction.nominal * memory)),
        _Wire(TransportFormat.PACKED_4BIT, PACKED4_BITS,
              1.0 / (assumed.packed_decode_fraction.nominal * memory)),
    )}


@dataclass(frozen=True)
class BudgetResult:
    """Best configuration under one budget; speedup is step time over the streamer's."""

    transport: TransportFormat
    budget_bytes: int
    step_time_s: float
    peak_vram_bytes: int
    ring_slab_bytes: int
    staging_slab_bytes: int
    resident_tensor_bytes: int
    activation_bytes: int
    resident_blocks: int
    ring_slots: int
    fits_budget: bool
    speedup: float = 1.0


OutcomeKey = tuple[PolicyId, WeightBasis, BudgetKind]


@dataclass(frozen=True)
class _Candidate:
    """A policy configuration; tiles split each block into equal parts."""

    spec: PolicySpec
    basis: WeightBasis
    wire: _Wire
    encoded: bool
    ring_slots: int
    tile_block: np.ndarray
    tiles_per_block: np.ndarray
    ring_bytes: int
    staging_bytes: int


def _build_candidates(
    blocks: np.ndarray, codec: CodecMode, wires: Mapping[TransportFormat, _Wire]
) -> Iterator[_Candidate]:
    for spec in POLICIES:
        for basis, slots, limit in itertools.product(
            WeightBasis, spec.ring_slots, spec.max_slab_bytes
        ):
            tiles = -(-2 * blocks // limit)
            slab_params = int((-(-blocks // tiles)).max())
            wire = wires[spec.transports[basis][codec]]
            encoded = wire.transport is not TransportFormat.RAW_BF16
            staging = slots * math.ceil(slab_params * wire.bits_per_weight / 8) * int(encoded)
            yield _Candidate(
                spec, basis, wire, encoded, slots, np.repeat(np.arange(blocks.size), tiles),
                tiles, slots * 2 * slab_params, staging,
            )


def evaluate_policies(
    model: ModelSpec, gpu: GpuProfile, workload: Workload, codec: CodecMode,
    assumed: AssumedParameters,
) -> dict[OutcomeKey, BudgetResult]:
    """Model one denoising step of every policy at nominal parameters."""
    blocks = np.array(model.block_params, dtype=np.int64)
    tokens = workload.latent_tokens + model.joint_text_tokens
    activation = math.ceil(assumed.activation_multiplier.nominal * tokens * model.width * 2)
    # Two operations per weight and token, plus joint attention over all tokens.
    flops = 2.0 * np.array(model.block_token_params) * tokens + 4.0 * tokens**2 * model.width
    block_compute = flops / (gpu.fp16_flops * assumed.compute_utilization.nominal)
    # Row k marks k evenly spread resident blocks.
    held_counts = np.arange(blocks.size + 1)
    patterns = np.diff(held_counts[:, None] * held_counts // blocks.size, axis=1).astype(bool)
    non_block = 2 * model.non_block_params

    candidates = list(_build_candidates(blocks, codec, _wire_costs(assumed, gpu)))
    footprints = [c.ring_bytes + c.staging_bytes + non_block + activation for c in candidates]
    smallest: dict[tuple[PolicyId, WeightBasis], int] = {}
    for c, footprint in zip(candidates, footprints):
        key = (c.spec.policy, c.basis)
        smallest[key] = min(smallest.get(key, footprint), footprint)
    equal = max(EQUAL_BUDGET_BYTES, *smallest.values())

    cases, columns = [], []
    width = max(c.tile_block.size for c in candidates)
    for (c, footprint), kind in itertools.product(zip(candidates, footprints), BudgetKind):
        fraction = c.spec.native_vram_fraction
        native = equal if fraction is None else int(gpu.vram_bytes * fraction)
        budget = {BudgetKind.EQUAL: equal, BudgetKind.NATIVE: native}[kind]
        stored = np.ceil((patterns * blocks).sum(axis=1) * c.wire.bits_per_weight / 8)
        held = int(np.flatnonzero(stored <= budget - footprint).max(initial=0))
        moved = ~patterns[held][c.tile_block]
        rate = gpu.h2d_bytes_per_s * c.spec.host_bandwidth_fraction * assumed.h2d_scale.nominal
        overhead = assumed.allocator_overhead_s.nominal * c.spec.allocations_per_transfer
        tile_params = (blocks / c.tiles_per_block)[c.tile_block]
        # Resident encoded blocks still decode into a slab; resident BF16 does not.
        arrays = (
            moved * (tile_params * c.wire.bits_per_weight / 8 / rate + overhead),
            tile_params * 2 * c.wire.decode_s_per_byte,
            block_compute[c.tile_block] * (1.0 / c.tiles_per_block)[c.tile_block],
            moved | c.encoded,
        )
        columns.append([np.pad(a, (0, width - a.size)) for a in arrays])
        resident = non_block + int(stored[held])
        peak = footprint - non_block + resident
        cases.append(((c.spec.policy, c.basis, kind), BudgetResult(
            c.wire.transport, budget, 0.0, peak, c.ring_bytes, c.staging_bytes, resident,
            activation, held, c.ring_slots, peak <= budget,
        )))

    stacked = [np.tile(np.array(column), (1, model.guidance_passes)) for column in zip(*columns)]
    times = simulate_timeline(*stacked, np.array([result.ring_slots for _, result in cases]))
    options: dict[OutcomeKey, list[BudgetResult]] = {}
    for (key, result), step in zip(cases, times.tolist()):
        options.setdefault(key, []).append(replace(result, step_time_s=step))
    best = {key: min(results, key=_preference) for key, results in options.items()}
    return {
        (policy, *rest): replace(result, speedup=result.step_time_s / best[
            PolicyId.STATIC_SLAB_STREAMER, *rest].step_time_s)
        for (policy, *rest), result in best.items()
    }


def _preference(result: BudgetResult) -> tuple[bool, float]:
    """Order by speed among results in budget, then by size among the rest."""
    fits = result.fits_budget
    return not fits, result.step_time_s if fits else result.peak_vram_bytes


@dataclass(frozen=True)
class SotaRow:
    """One policy in one cell; step_time_s and peak_vram_bytes repeat equal_budget."""

    model: str
    gpu: str
    workload: str
    codec: CodecMode
    policy: PolicyId
    evidence_kind: EvidenceKind
    provenance: Mapping[str, ProvenanceKind]
    exactness_claim: str
    step_time_s: float
    peak_vram_bytes: int
    equal_budget: BudgetResult
    native_budget: BudgetResult
    matched_equal_budget: BudgetResult
    target_speedup: float
    target_peak_vram_bytes: int | None
    target_met: bool


@dataclass(frozen=True)
class SotaReport:
    evidence_kind: EvidenceKind
    disclaimer: str
    assumed_parameters: AssumedParameters
    rows: tuple[SotaRow, ...]

    def canonical_json(self) -> str:
        return json.dumps(asdict(self), sort_keys=True, separators=(",", ":"), allow_nan=False)

    def write(self, path: Path) -> None:
        path.write_text(self.canonical_json(), encoding="utf-8")


def _cell_rows(
    model: ModelSpec, gpu: GpuProfile, workload: Workload, codec: CodecMode,
    assumed: AssumedParameters,
) -> Iterator[SotaRow]:
    outcomes = evaluate_policies(model, gpu, workload, codec, assumed)
    provenance = {
        "block_params": model.groups[0].stored_provenance,
        "block_token_params": model.groups[0].per_token_provenance,
        "model_width": model.width_provenance,
        "model_runtime": model.runtime_provenance,
        "workload": workload.provenance,
        "gpu": gpu.provenance,
        "timeline_parameters": ProvenanceKind.ASSUMED,
        "policy_parameters": ProvenanceKind.ASSUMED,
    }
    for spec in POLICIES:
        equal = outcomes[spec.policy, WeightBasis.PRIMARY, BudgetKind.EQUAL]
        limit = spec.target_peak_vram_bytes
        yield SotaRow(
            model.name, gpu.name, workload.name, codec, spec.policy, EvidenceKind.MODELED,
            provenance, CODECS[codec].exactness_claim, equal.step_time_s, equal.peak_vram_bytes,
            equal, outcomes[spec.policy, WeightBasis.PRIMARY, BudgetKind.NATIVE],
            outcomes[spec.policy, WeightBasis.MATCHED, BudgetKind.EQUAL],
            spec.target_speedup, limit,
            equal.speedup >= spec.target_speedup and equal.peak_vram_bytes <= (limit or math.inf),
        )


def run_sota_comparison(
    models: Sequence[ModelSpec] = build_model_catalog(),
    gpus: Sequence[GpuProfile] = build_gpu_catalog(),
    assumed: AssumedParameters = build_assumed_parameters(),
) -> SotaReport:
    """Evaluate every model, GPU, workload and codec cell at nominal parameters."""
    rows = tuple(
        row
        for model, gpu, codec in itertools.product(models, gpus, CodecMode)
        for workload in build_workload_grid(model)
        for row in _cell_rows(model, gpu, workload, codec, assumed)
    )
    return SotaReport(EvidenceKind.MODELED, DISCLAIMER, assumed, rows)
