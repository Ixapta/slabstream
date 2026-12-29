"""Hook plans that attach the static slab ring to Diffusers or ComfyUI block lists.

Nothing here imports torch, diffusers or comfy; running a plan inside those frameworks is
an untested DESIGN_CONTRACT:
* A block runs tile by tile; each tile (a unit) fits one slab and has a hook before and after.
* The pre-forward hook of unit ``issued_at_unit`` queues a unit's copy and decode. The copy
  waits for the release of the slot's last user, and compute for ``ready_event``.
* The post-forward hook waits for the unit's compute and signals ``release_event``.
* Slot rotation restarts with every step, so every step uses the same offsets.
* The ring is reserved once, before the first hook.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from enum import StrEnum
from itertools import product
from typing import NamedTuple

from .cuda_build_gate import EvidenceKind
from .dit_catalog import ModelSpec
from .slab_oracle import CODECS, GROUP_ELEMENTS, PACKED_CODEBOOKS, CodecMode
from .wan_prefetcher import Expert, PrefetchPlan

FREE_EVENT = "free"
RING_DEPTHS = (2, 3, 4)
TILE_ALIGNMENT = 256
MIN_TILE_BYTES = 128 * 2**20
MAX_TILE_BYTES = 2048 * 2**20
WARP_UNPACK_WIDTHS = (8, 16, 32)
MAX_BOUNDARY_LEAD_STEPS = 8


class ScheduleConfigError(ValueError):
    """A schedule config field is out of range; ``field`` names it."""

    def __init__(self, field: str, value: object) -> None:
        super().__init__(f"schedule config field {field} is out of range: {value!r}")
        self.field = field


@dataclass(frozen=True)
class StreamScheduleConfig:
    ring_depth: int
    tile_bytes: int
    warp_unpack_width: int
    codec: CodecMode
    lookahead_blocks: int
    boundary_lead_steps: int  # used only by models with two experts


def _whole(value: object, low: int, high: int) -> bool:
    return type(value) is int and low <= value <= high


_SCHEDULE_FIELD_RULES = {
    "ring_depth": lambda s: _whole(s.ring_depth, RING_DEPTHS[0], RING_DEPTHS[-1]),
    "tile_bytes": lambda s: (
        _whole(s.tile_bytes, MIN_TILE_BYTES, MAX_TILE_BYTES) and s.tile_bytes % TILE_ALIGNMENT == 0
    ),
    "warp_unpack_width": lambda s: (
        type(s.warp_unpack_width) is int and s.warp_unpack_width in WARP_UNPACK_WIDTHS
    ),
    "codec": lambda s: isinstance(s.codec, CodecMode),
    "lookahead_blocks": lambda s: _whole(s.lookahead_blocks, 1, s.ring_depth - 1),
    "boundary_lead_steps": lambda s: _whole(s.boundary_lead_steps, 0, MAX_BOUNDARY_LEAD_STEPS),
}


def validate_schedule_config(schedule: StreamScheduleConfig) -> StreamScheduleConfig:
    """Return the schedule config, or raise for its first invalid field."""
    for field, rule in _SCHEDULE_FIELD_RULES.items():
        if not rule(schedule):
            raise ScheduleConfigError(field, getattr(schedule, field))
    return schedule


class HookPlanError(ValueError):
    """The block list or the prefetch plan does not fit."""


class Framework(StrEnum):
    DIFFUSERS = "diffusers"
    COMFYUI = "comfyui"


class HookPhase(StrEnum):
    PRE_FORWARD = "pre_forward"
    POST_FORWARD = "post_forward"


class HookAction(StrEnum):
    BIND_SLAB = "bind_slab"
    RELEASE_SLAB = "release_slab"


# Where code runs before and after one block.
ATTACH_POINTS = {
    Framework.DIFFUSERS: ("ModelHook.pre_forward", "ModelHook.post_forward"),
    Framework.COMFYUI: (
        "patches_replace.dit: before original_block", "patches_replace.dit: after original_block"),
}


class CatalogBlock(NamedTuple):
    """Stands in for a framework module, and for its only tensor."""

    elements: int

    def parameters(self) -> Iterable[CatalogBlock]:
        return (self,)

    def numel(self) -> int:
        return self.elements


def catalog_blocks(model: ModelSpec) -> tuple[CatalogBlock, ...]:
    """The blocks of every expert, high-noise expert first."""
    return tuple(map(CatalogBlock, model.block_params)) * model.experts


@dataclass(frozen=True)
class HookDescriptor:
    phase: HookPhase
    action: HookAction
    attach_point: str
    step: int
    pass_index: int
    module_index: int  # position in the block list
    tile: int
    slot: int
    slab_byte_offset: int
    element_range: tuple[int, int]  # part of the block's weights
    payload_range: tuple[int, int]  # part of the block's pinned payload
    issued_at_unit: int
    wait_event: str
    ready_event: str
    release_event: str


@dataclass(frozen=True)
class HookPlan:
    framework: Framework
    schedule: StreamScheduleConfig
    slab_bytes: int
    ring_bytes: int
    boundary_step: int
    staging_start_step: int
    hooks: tuple[HookDescriptor, ...]
    live_integration: EvidenceKind

    def step_offsets(self, step: int) -> tuple[int, ...]:
        return tuple(
            hook.slab_byte_offset for hook in self.hooks
            if hook.step == step and hook.phase is HookPhase.PRE_FORWARD
        )


def payload_capacity(codec: CodecMode, count: int) -> int:
    """Encoded bytes to reserve; an optimal exponent code needs at most 8 bits per element."""
    argument = GROUP_ELEMENTS if codec in PACKED_CODEBOOKS else 8 * count
    return CODECS[codec].layout(count, argument)[1]


def _split_block(elements: int, schedule: StreamScheduleConfig) -> list[tuple]:
    """Index, element range and payload range of the fewest near-equal tiles that fit a slab."""
    count = -(-2 * elements // schedule.tile_bytes)
    cuts = [elements * index // count for index in range(count + 1)]
    tiles, position = [], 0
    for index, (begin, end) in enumerate(zip(cuts, cuts[1:])):
        size = payload_capacity(schedule.codec, end - begin)
        tiles.append((index, (begin, end), (position, position + size)))
        position += size
    return tiles


def _visits(
    block_count: int, steps: int, guidance_passes: int, prefetch: PrefetchPlan | None,
    schedule: StreamScheduleConfig,
) -> list[tuple[int, int, int]]:
    if prefetch is None:
        return [*product(range(steps), range(guidance_passes), range(block_count))]
    if block_count != len(Expert) * prefetch.block_count:
        raise HookPlanError("the block list must hold the high-noise, then the low-noise blocks")
    if prefetch.lookahead != schedule.lookahead_blocks:
        raise HookPlanError("the prefetch plan was made for another lookahead")
    first = {expert: index * prefetch.block_count for index, expert in enumerate(Expert)}
    return [(e.step, e.pass_index, first[e.expert] + e.block) for e in prefetch.queue]


def _plan(
    framework: Framework, schedule: StreamScheduleConfig, blocks: Sequence[CatalogBlock], *,
    steps: int = 2, guidance_passes: int = 1, prefetch: PrefetchPlan | None = None,
) -> HookPlan:
    validate_schedule_config(schedule)
    sizes = [sum(tensor.numel() for tensor in block.parameters()) for block in blocks]
    if not sizes or min(sizes) < 1 or min(steps, guidance_passes) < 1:
        raise HookPlanError("a plan needs non-empty blocks, a step and a pass")
    visits = _visits(len(sizes), steps, guidance_passes, prefetch, schedule)
    tiles = [_split_block(size, schedule) for size in sizes]
    largest = max(2 * (end - begin) for split in tiles for _, (begin, end), _ in split)
    slab_bytes = -(-largest // TILE_ALIGNMENT) * TILE_ALIGNMENT

    units = [(*visit, *tile) for visit in visits for tile in tiles[visit[2]]]
    hooks, last_release = [], [FREE_EVENT] * schedule.ring_depth
    current_step, first_unit = -1, 0
    for unit, (step, pass_index, module, tile, elements, payload) in enumerate(units):
        if step != current_step:
            current_step, first_unit = step, unit
        slot = (unit - first_unit) % schedule.ring_depth
        release = f"release/{unit}"
        waits = last_release[slot], f"compute/{unit}"
        for *kind, wait in zip(HookPhase, HookAction, ATTACH_POINTS[framework], waits):
            hooks.append(HookDescriptor(
                *kind, step, pass_index, module, tile, slot, slot * slab_bytes, elements, payload,
                max(0, unit - schedule.lookahead_blocks), wait, f"ready/{unit}", release,
            ))
        last_release[slot] = release
    boundary = visits[-1][0] + 1 if prefetch is None else prefetch.boundary_step
    return HookPlan(
        framework, schedule, slab_bytes, schedule.ring_depth * slab_bytes, boundary,
        max(0, boundary - schedule.boundary_lead_steps), tuple(hooks), EvidenceKind.DESIGN_CONTRACT,
    )


def plan_diffusers_hooks(
    schedule: StreamScheduleConfig, blocks: Sequence[CatalogBlock], **options: object,
) -> HookPlan:
    """Plan hooks for blocks whose ``parameters()`` have ``numel()``, as torch modules do.

    Options are ``steps`` and ``guidance_passes``, or ``prefetch``, which determines both.
    """
    return _plan(Framework.DIFFUSERS, schedule, blocks, **options)


def plan_comfyui_hooks(
    schedule: StreamScheduleConfig, blocks: Sequence[CatalogBlock], **options: object,
) -> HookPlan:
    """Like plan_diffusers_hooks, for a ComfyUI block list."""
    return _plan(Framework.COMFYUI, schedule, blocks, **options)
