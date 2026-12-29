"""Block prefetch across the high-noise to low-noise expert handoff.

``simulate_handoff`` is a timeline model, not a measurement: link and GPU are serial
lanes, a ring slot is busy from the start of its transfer until its block has run, and
the low-noise expert is staged into pinned memory block by block.
"""

import math
from collections.abc import Sequence
from enum import StrEnum
from fractions import Fraction
from itertools import product
from typing import NamedTuple

from slabstream.dit_catalog import build_model_catalog


class Expert(StrEnum):
    HIGH_NOISE = "HIGH_NOISE"
    LOW_NOISE = "LOW_NOISE"


class StagingPolicy(StrEnum):
    PREDICTIVE = "PREDICTIVE"  # staging starts lead_steps before the boundary step
    REACTIVE = "REACTIVE"  # staging starts with the boundary step


class PrefetchEntry(NamedTuple):
    step: int
    pass_index: int
    expert: Expert
    block: int
    issue_step: int  # the step running when the lookahead requests this block


class PrefetchPlan(NamedTuple):
    step_count: int
    boundary_step: int
    block_count: int
    lookahead: int
    staging_s: float
    lead_steps: int
    queue: tuple[PrefetchEntry, ...]


class HandoffReport(NamedTuple):
    steady_step_s: float
    boundary_step_s: float

    @property
    def stall_s(self) -> float:
        return self.boundary_step_s - self.steady_step_s


def _require(condition: object, message: str) -> None:
    if not condition:
        raise ValueError(message)


def expert_boundaries() -> dict[str, float]:
    """Normalized boundary timestep per task, from the two-expert catalog entry."""
    [model] = [model for model in build_model_catalog() if model.experts == 2]
    return {entry.task: entry.normalized_timestep for entry in model.boundaries}


def compute_boundary_step(timesteps: Sequence[float], boundary: float) -> int:
    """First step whose normalized timestep is below the boundary, or len(timesteps)."""
    ordered = all(later <= earlier for earlier, later in zip(timesteps, timesteps[1:]))
    _require(len(timesteps) and ordered and all(0 <= t <= 1 for t in timesteps),
             "timesteps must fall within [0, 1] and never rise")
    return next((step for step, t in enumerate(timesteps) if t < boundary), len(timesteps))


def plan_expert_prefetch(
    timesteps: Sequence[float], boundary: float, *, block_count: int, guidance_passes: int,
    lookahead: int, staging_bytes: int, staging_bytes_per_s: float, step_time_s: float,
) -> PrefetchPlan:
    """Order every block visit and compute how early staging must start."""
    _require(guidance_passes >= 1 and 1 <= lookahead <= min(3, block_count - 2),
             "invalid pass count or lookahead")
    _require(min(staging_bytes, staging_bytes_per_s, step_time_s) > 0, "staging must be positive")
    boundary_step = compute_boundary_step(timesteps, boundary)
    visits = [*product(range(len(timesteps)), range(guidance_passes), range(block_count))]
    queue = tuple(PrefetchEntry(
        step, pass_index, Expert.LOW_NOISE if step >= boundary_step else Expert.HIGH_NOISE, block,
        visits[max(0, index - lookahead)][0],
    ) for index, (step, pass_index, block) in enumerate(visits))
    lead = Fraction(staging_bytes) / (Fraction(staging_bytes_per_s) * Fraction(step_time_s))
    return PrefetchPlan(
        len(timesteps), boundary_step, block_count, lookahead,
        staging_bytes / staging_bytes_per_s, math.ceil(lead), queue,
    )


def _boundary_step_time(
    plan: PrefetchPlan, transfer_s: float, busy_s: float, lead_steps: int, staging_s: float,
) -> float:
    staging_step = max(0, plan.boundary_step - lead_steps)
    slot_free = [0.0] * (plan.lookahead + 1)
    step_ends = [0.0] * (plan.step_count + 1)  # step_ends[k] is the start of step k
    link_end = gpu_end = 0.0
    for index, entry in enumerate(plan.queue):
        slot = index % len(slot_free)
        start = max(link_end, slot_free[slot])
        if entry.expert is Expert.LOW_NOISE:
            staged = staging_s * (entry.block + 1) / plan.block_count
            start = max(start, step_ends[staging_step] + staged)
        link_end = start + transfer_s
        gpu_end = slot_free[slot] = max(link_end, gpu_end) + busy_s
        step_ends[entry.step + 1] = gpu_end
    return step_ends[plan.boundary_step + 1] - step_ends[plan.boundary_step]


def simulate_handoff(
    plan: PrefetchPlan, transfer_s: float, busy_s: float, policy: StagingPolicy,
) -> HandoffReport:
    """Compare the boundary step with a steady-state step, the same one without staging."""
    _require(0 < plan.boundary_step < plan.step_count, "the schedule has no expert handoff")
    _require(transfer_s > 0 and busy_s > 0, "durations must be positive")
    lead = plan.lead_steps if policy is StagingPolicy.PREDICTIVE else 0
    steady = _boundary_step_time(plan, transfer_s, busy_s, plan.boundary_step, 0.0)
    return HandoffReport(
        steady, _boundary_step_time(plan, transfer_s, busy_s, lead, plan.staging_s))
