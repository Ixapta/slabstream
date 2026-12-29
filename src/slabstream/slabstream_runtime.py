"""Run a model whose weights exceed VRAM by streaming its blocks through a static slab ring.

Hooks point each streamed block, or its attention and MLP modules, at a ring slot while it runs.
Weights are read-only meanwhile.
"""

import os
import tempfile
from collections import Counter, namedtuple
from collections.abc import Mapping
from ctypes import byref, c_uint64, c_void_p
from dataclasses import dataclass
from enum import StrEnum
from functools import partial
from itertools import groupby, product
from math import inf
from operator import attrgetter, index, itemgetter
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from slabstream.mixed_dtype_slab import (
    LoraPolicy, MicroSlabMode, SlabTensor, _plan, _raw_bytes, discover_model_stages,
    pack_mixed_block_layout, partition_micro_slabs,
)
from slabstream.slab_abi_bridge import SlabAbiError
from slabstream.v5_native_bridge import V5Engine, _check, load_v5_engine

ALIGNMENT = 256
_HANDLE = "_slabstream_handle"

# Tensors that stay or stream together, and the module whose hooks show them. stage_id is a path.
# has_child_hooks marks a part hooked to its block while other parts are hooked to its children.
_Part = namedtuple(
    "_Part", "block_pos hook_target role tensors slab_bytes stage_id has_child_hooks")


class SlabStreamError(ValueError):
    """The model cannot be streamed, and is left as it was."""


class ExecutionBackend(StrEnum):
    AUTO = "auto"
    CUDA_NATIVE = "cuda_native"
    PYTORCH_STREAMS = "pytorch_streams"
    CPU_SIMULATED = "cpu_simulated"


class ResidencyStrategy(StrEnum):
    INTERLEAVED_RAW = "interleaved_raw"
    SELECTIVE_IXSB_V3 = "selective_ixsb_v3"  # sends a slab encoded if that is smaller
    MICRO_SLAB_SPLIT = "micro_slab_split"  # raw; residents are attention or MLP parts
    STREAM_ALL = "stream_all"


class LifecycleState(StrEnum):
    ATTACHED = "attached"
    PRIMED = "primed"  # the ring holds a block
    CLOSED = "closed"


def _require(rules):
    for rule, holds in rules.items():
        if not holds:
            raise SlabStreamError(rule)


@dataclass(frozen=True)
class SlabStreamConfig:
    vram_budget_gb: float = 12.0  # units of 2**30 bytes
    activation_reserve_gb: float = 1.6
    ring_depth: int = 3
    backend: ExecutionBackend = ExecutionBackend.AUTO
    residency: ResidencyStrategy = ResidencyStrategy.INTERLEAVED_RAW
    lora_policy: LoraPolicy = LoraPolicy.PINNED
    micro_slab_mode: MicroSlabMode = MicroSlabMode.WHOLE_BLOCK
    block_list_attrs: tuple[str, ...] = ()
    pcie_bw_gbps: float = 12.3  # GB/s
    compression_bw_threshold_gbps: float = 8.0
    host_pin_budget_gb: float = 4.0  # page-locked slabs; the others go through a bounce pool

    def __post_init__(self):
        _require({
            "vram_budget_gb must be positive and finite": 0 < self.vram_budget_gb < inf,
            "activation_reserve_gb must be below vram_budget_gb":
                0 <= self.activation_reserve_gb < self.vram_budget_gb,
            "ring_depth must be in 2..8": 2 <= index(self.ring_depth) <= 8,
            "block_list_attrs must be a sequence": not isinstance(self.block_list_attrs, str),
            "host_pin_budget_gb must be positive and finite": 0 < self.host_pin_budget_gb < inf,
        })
        self.recommend(0)
        for name in "backend", "residency", "lora_policy", "micro_slab_mode", "block_list_attrs":
            kind = type(getattr(SlabStreamConfig, name))
            object.__setattr__(self, name, kind(getattr(self, name)))

    def recommend(self, resident_fraction: float) -> ResidencyStrategy:
        return select_compression_mode(
            self.pcie_bw_gbps, resident_fraction=resident_fraction,
            compression_bw_threshold_gbps=self.compression_bw_threshold_gbps)


def select_compression_mode(
    pcie_bw_gbps: float, *, resident_fraction: float, compression_bw_threshold_gbps: float = 8.0,
) -> ResidencyStrategy:
    """Raw copies won at 8 GB/s or more in L4 benchmarks, whatever the resident_fraction."""
    _require({
        "pcie_bw_gbps and its threshold must be positive":
            0 < pcie_bw_gbps < inf and 0 < compression_bw_threshold_gbps < inf,
        "resident_fraction must be in 0..1": 0 <= resident_fraction <= 1})
    raw, encoded, *_ = ResidencyStrategy
    return raw if pcie_bw_gbps >= compression_bw_threshold_gbps else encoded


@dataclass
class SlabStreamStats:
    resident_bytes: int  # blocks only
    streamed_bytes: int  # per forward pass, before encoding
    streamed_blocks: int
    peak_vram_bytes: int  # planned, with the activation reserve
    recommended_residency: ResidencyStrategy
    ring_allocations: int = 0
    frag_delta_bytes: int = 0  # allocated beyond the plan
    uploaded_bytes: int = 0
    slot_bytes: int = 0
    streamed_slabs: int = 0  # ring loads per forward pass
    host_pinned_bytes: int = 0  # slabs staged by pin(), within host_pin_budget_gb
    slabs_streamed: int = 0  # ring loads so far


def _is_torch(tensor):
    return hasattr(tensor, "untyped_storage")


def _raw_view(tensor):
    """Borrow contiguous host storage, including the raw bits of BF16 weights."""
    raw = getattr(tensor, "raw", tensor)
    if _is_torch(raw):
        import torch
        raw = raw.detach()
        if raw.device.type != "cpu" or not raw.is_contiguous():
            raw = raw.cpu().contiguous()
        return raw.reshape(-1).view(torch.uint8)
    if not raw.flags.c_contiguous:
        raw = np.ascontiguousarray(raw)
    return raw.reshape(-1).view(np.uint8)


@dataclass(frozen=True, slots=True)
class _ZeroCopySlab:
    """Aligned layout over the original weights. Only the destination needs padding."""

    slab_bytes: int
    slices: tuple[tuple[int, int, object], ...]

    @property
    def nbytes(self):
        return self.slab_bytes

    @property
    def staging_alloc_bytes(self):
        return 0

    def is_pinned(self):
        return False

    def copy_into_numpy(self, dst):
        for offset, length, view in self.slices:
            dst[offset:offset + length] = view.numpy() if _is_torch(view) else view

    def copy_into_torch(self, dst, torch_mod):
        for offset, length, view in self.slices:
            src = torch_mod.from_numpy(view) if isinstance(view, np.ndarray) else view
            dst[offset:offset + length].copy_(src)


def _named(module, **options):
    return {name: tensor for kind in ("named_parameters", "named_buffers") if hasattr(module, kind)
            for name, tensor in getattr(module, kind)(**options)}


def _outside(model, blocks):
    known = {id(tensor): tensor for *_, named in blocks for tensor in named.values()}
    paths, options = tuple(f"{path}." for path, *_ in blocks), {}
    if any(map(_is_torch, known.values())):  # also name tensors that are tied to a block
        known, options = {}, {"remove_duplicate": False}
    return {name: tensor for name, tensor in _named(model, **options).items()
            if id(tensor) not in known and not name.startswith(paths)}


def _facade(tensors):
    return SimpleNamespace(named_parameters=tensors.items, named_buffers={}.items)


def _aligned(size):
    return -(-size // ALIGNMENT) * ALIGNMENT


def _typed(chunk, like):
    if isinstance(like, SlabTensor):
        return like._replace(raw=_typed(chunk, like.raw))
    if _is_torch(like):
        import torch
        chunk = torch.as_tensor(chunk)
    return chunk.view(like.dtype).reshape(like.shape)


def _setters(owner, name, tensor):
    """Find the attributes and dict entries that hold a duck-typed tensor."""
    if _is_torch(tensor):
        return [partial(setattr, tensor, "data")]
    table = owner if isinstance(owner, dict) else getattr(owner, "__dict__", {})
    tables = [table, *(value for value in table.values() if isinstance(value, dict))]
    found = [partial(table.__setitem__, key) for table in tables
             for key, value in table.items() if value is tensor]
    first, _, rest = name.partition(".")
    if found or not rest:
        return found
    child = owner[first] if isinstance(owner, Mapping) else getattr(owner, first, None)
    return _setters(owner[int(first)] if child is None else child, rest, tensor)


class _Binding:
    """A tensor of the model, and its view in the arena."""

    def __init__(self, tensor):
        self.tensor, self.setters, self.view = tensor, [], None
        self.original = tensor.data if _is_torch(tensor) else tensor
        self.size = getattr(tensor, "raw", tensor).nbytes


def _show(bindings, name):
    """Point the model at the view or the original of each tensor."""
    for binding in bindings:
        for setter in binding.setters:
            setter(getattr(binding, name))


class _HostArena:
    """One allocation: ring slots, staging slots, then the tensors that stay."""

    def __init__(self, size, depth, slot_bytes, staging_slots, engine):
        self.slot_bytes, self.depth, self.engine = slot_bytes, depth, engine
        self.staging_slots, self.memory = staging_slots, self._allocate(size)

    def _allocate(self, size):
        raw = np.empty(size + ALIGNMENT, np.uint8)
        return raw[-raw.ctypes.data % ALIGNMENT:][:size]

    def pin(self, slab):
        return slab

    def stage_unpinned(self, slab):
        """Keep a slab that is beyond the pin budget in pageable memory."""
        return slab

    def place(self, offset, data):
        if isinstance(data, _ZeroCopySlab):
            data.copy_into_numpy(self.memory[offset:offset + data.nbytes])
        else:
            self.memory[offset:offset + data.size] = data

    def upload(self, slot, data, encoded):
        if encoded:
            staging = self.memory[(self.depth + slot) * self.slot_bytes:][:data.size]
            staging[:] = data
            data = self.engine.decode_v3(staging).view(np.uint8)
        self.place(slot * self.slot_bytes, data)

    def finish(self, *_):
        """Only devices wait."""

    wait_ready = release = finish


class _TorchArena(_HostArena):
    """Copies on its own stream. Events order copies and blocks."""

    _bounce = None  # a pinned buffer per ring slot, made for the first slab that is not pinned

    def __init__(self, *arguments):
        import torch
        self.torch, self.cuda = torch, torch.cuda
        super().__init__(*arguments)
        self.cuda.synchronize()  # earlier work may still use this memory
        self.stream = self.cuda.Stream()
        self.filled, self.done = ([self.cuda.Event() for _ in range(self.depth)] for _ in (0, 1))

    def _allocate(self, size):
        return self.torch.empty(size, dtype=self.torch.uint8, device="cuda")

    def pin(self, slab):
        if isinstance(slab, _ZeroCopySlab):
            buf = self.torch.empty(slab.nbytes, dtype=self.torch.uint8).pin_memory()
            slab.copy_into_torch(buf, self.torch)
            return buf
        return self.torch.from_numpy(slab).pin_memory()

    def stage_unpinned(self, slab):
        if isinstance(slab, _ZeroCopySlab):
            return slab
        return self.torch.from_numpy(slab)

    def place(self, offset, data):
        if isinstance(data, _ZeroCopySlab):
            data.copy_into_torch(self.memory[offset:offset + data.nbytes], self.torch)
        else:
            self.memory[offset:offset + data.size].copy_(self.torch.from_numpy(data))

    def _settle(self, slot):
        """Wait on the host for the last copy into a slot."""
        self.filled[slot].synchronize()

    def _wait_bounce(self, slot):
        if self._bounce_busy[slot]:
            self._settle(slot)
            self._bounce_busy[slot] = False

    def _pinned(self, slot, data):
        """Return the data in pinned memory: as it is, or in the bounce buffer of its slot."""
        if data.is_pinned():
            return data
        if self._bounce is None:
            self._bounce = [self.torch.empty(self.slot_bytes, dtype=self.torch.uint8).pin_memory()
                            for _ in range(self.depth)]
            self._bounce_busy = [False] * self.depth
        self._wait_bounce(slot)  # the preceding upload may still read this buffer
        bounce = self._bounce[slot][:data.nbytes]
        if isinstance(data, _ZeroCopySlab):
            data.copy_into_torch(bounce, self.torch)
        else:
            bounce.copy_(data)
        return bounce

    def upload(self, slot, data, encoded):
        source = self._pinned(slot, data)
        self.stream.wait_event(self.done[slot])
        with self.cuda.stream(self.stream):
            self.memory[slot * self.slot_bytes:][:source.nbytes].copy_(source, non_blocking=True)
        self.stream.record_event(self.filled[slot])
        if source is not data:
            self._bounce_busy[slot] = True
            # Keep one fence per legacy pageable tensor. Raw slabs defer it until reuse.
            if not isinstance(data, _ZeroCopySlab):
                self._wait_bounce(slot)

    def wait_ready(self, slot):
        self.cuda.current_stream().wait_event(self.filled[slot])

    def release(self, slot):
        self.cuda.current_stream().record_event(self.done[slot])

    def synchronize(self):
        self.cuda.synchronize()
        if self._bounce is not None:
            self._bounce_busy = [False] * self.depth

    finish = synchronize


class _NativeArena(_TorchArena):
    """Leaves copies, decoding and events to the CUDA engine."""

    def __init__(self, *arguments):
        super().__init__(*arguments)
        self.handle, base = c_void_p(), self.memory.data_ptr()
        if self.slot_bytes:
            size, staging = c_uint64(self.slot_bytes), base + self.depth * self.slot_bytes
            _check(self.engine.library.ixs_cuda_engine_attach(
                c_void_p(base), size, self.depth, c_void_p(staging), size, self.staging_slots,
                byref(self.handle)))

    def _call(self, name, *arguments):
        _check(getattr(self.engine.library, name)(self.handle, *arguments))

    def _settle(self, slot):
        self._call("ixs_cuda_wait_ready", slot, c_void_p(self.stream.cuda_stream))
        self.stream.synchronize()

    def upload(self, slot, data, encoded):
        pinned = self._pinned(slot, data)
        source = c_void_p(pinned.data_ptr()), c_uint64(pinned.nbytes)
        if encoded:
            self._call("ixs_cuda_async_h2d_and_decode_v3", slot, slot, *source)
        else:
            self._call("ixs_cuda_async_h2d_raw", slot, *source)
        if pinned is not data:
            self._bounce_busy[slot] = True

    def wait_ready(self, slot, name="ixs_cuda_wait_ready"):
        self._call(name, slot, c_void_p(self.cuda.current_stream().cuda_stream))

    def release(self, slot):
        self.wait_ready(slot, "ixs_cuda_release_slot")

    def finish(self):
        super().finish()
        if self.handle:
            self.engine.library.ixs_cuda_engine_destroy(self.handle)


_ARENAS = {"cuda_native": _NativeArena, "pytorch_streams": _TorchArena, "cpu_simulated": _HostArena}


def _select_backend(config, engine, bindings):
    _, native, streams, simulated = ExecutionBackend
    usable = [simulated]
    if all(_is_torch(binding.tensor) for binding in bindings):
        import torch
        if torch.cuda.is_available():
            usable.append(streams)
            if hasattr(getattr(engine, "library", None), "ixs_cuda_engine_attach"):
                usable.append(native)
    backend = usable[-1] if config.backend is ExecutionBackend.AUTO else config.backend
    _require({f"{backend} needs CUDA, torch tensors and, if native, a CUDA lib": backend in usable})
    if config.residency is ResidencyStrategy.SELECTIVE_IXSB_V3:
        decodes = engine is not None and backend is not streams
        _require({f"selective_ixsb_v3 needs lib, and not {streams}": decodes})
    return backend


def _hookable(module):
    # Containers such as ModuleList accept hooks, but torch never calls them.
    forward = getattr(module, "forward", None)
    return (callable(forward) and getattr(forward, "__name__", "") != "_forward_unimplemented"
            and hasattr(module, "register_forward_pre_hook")
            and hasattr(module, "register_forward_hook"))


def _resolve_hook_targets(block, role, part_layout, own_tensors, split_enabled):
    """Return (hook target, tensors, slab bytes) per hookable child, whatever the role.

    Only what no child can show, such as a parameter of the block itself, is left to the block.
    """
    modules, groups = getattr(block, "_modules", {}), {}
    for item in part_layout.slices:
        child, dot, _ = item.name.partition(".")
        module = modules.get(child, getattr(block, child, None)) if split_enabled and dot else None
        target = module if _hookable(module) else block
        groups.setdefault(id(target), (target, {}))[1][item.name] = own_tensors[item.name]
    return [(target, tensors, _plan(_facade(tensors), policy=LoraPolicy.COPACKED)[0].slab_bytes)
            for target, tensors in groups.values()]


def _coarse_labels(parts):
    """Label the children in a block: MLP or not, else balanced halves."""
    labels = {}
    for _, group in groupby(parts, key=itemgetter(0)):
        group = [part for part in group if not part.has_child_hooks]
        by_role = {"attn", "mlp"} <= {part.role for part in group}
        middle = sum(part.slab_bytes for part in group) / 2
        for part in group:
            middle -= part.slab_bytes
            second = part.role == "mlp" if by_role else middle < -part.slab_bytes / 2
            labels.setdefault(id(part.hook_target), second)
    return labels


def _join(parts, units, slot_bytes):
    """Join the neighbours in a block that fit in a slot."""
    joined = []
    for unit in units:
        both = sum(joined[-1:], []) + unit
        owners = {(parts[at].block_pos, parts[at].has_child_hooks) for at in both}
        fits = len(owners) == 1 and _slot_bytes(parts, [both]) <= slot_bytes
        joined[len(joined) - fits:] = [both if fits else unit]
    return joined


def _stream_units(parts, streamed, ring_depth, labels):
    """Group the streamed parts that share a slot, in execution order.

    A block holds its own slot while its children run. A ring of two has no room for that, so
    there the block takes the parts of its children into its slot.
    """
    holding = {parts[at].block_pos for at in streamed if parts[at].has_child_hooks}
    units = {}
    for at in sorted(streamed, key=lambda at: (
            parts[at].block_pos, not parts[at].has_child_hooks, at)):
        block, target, *_ = parts[at]
        merges = ring_depth == 2 and block in holding
        label = None if merges else labels.get(id(target), id(target))
        units.setdefault((block, label), []).append(at)
    return [*units.values()]


def _slot_bytes(parts, units):
    return max((sum(parts[at].slab_bytes for at in unit) for unit in units), default=0)


def _choose_residents(parts, room, slots, residency, *, block_sizes=None, stage_sizes=None,
                      split_mode=MicroSlabMode.WHOLE_BLOCK):
    """Keep every part if they fit, else reserve the ring and keep parts of the largest blocks.

    stage_sizes has the largest block of each stage.
    """
    keeps, everything = residency is not ResidencyStrategy.STREAM_ALL, range(len(parts))
    if keeps and room >= sum(part.slab_bytes for part in parts):
        return {*everything}, []
    if block_sizes is None:
        block_sizes = Counter()
        for part in parts:
            block_sizes[part.block_pos] += part.slab_bytes
    if stage_sizes is None:
        stage_sizes = Counter()
        for block, *_, stage, _ in parts:
            stage_sizes[stage] = max(stage_sizes[stage], block_sizes[block])
    tiers, ranks = {}, []
    for at, part in enumerate(parts):
        size = stage_sizes[part.stage_id]
        tier = tiers.setdefault(size, {})
        # Any first few positions in golden-ratio order are spaced evenly.
        ranks.append((-size, tier.setdefault(part.block_pos, len(tier)) * 0.618034 % 1, at))

    ring_depth = slots // (1 + (residency is ResidencyStrategy.SELECTIVE_IXSB_V3))
    plans = [_coarse_labels(parts), {}][split_mode is MicroSlabMode.WHOLE_BLOCK:]
    for labels, depth in product(plans, (inf, ring_depth)):  # reserve for parts that merge
        unit_bytes = _slot_bytes(parts, _stream_units(parts, everything, depth, labels))
        left, chosen = room - slots * unit_bytes, set()
        small = sum(part.slab_bytes for part in parts
                    if part.role == "shared" and part.slab_bytes <= unit_bytes // 4)
        if labels and left < keeps * (small + 1):
            continue
        _require({f"vram_budget_gb is {-left / 2**30:.6f} too small": left >= 0})

        def rank(at, small=unit_bytes // 4):
            # Small norms would each fill a slot. Those of the block would even hold it while
            # its children run, so they go first.
            first = (split_mode is MicroSlabMode.ATTN_MLP_SPLIT and parts[at].role == "shared"
                     and parts[at].slab_bytes <= small)
            return not first, first and not parts[at].has_child_hooks, ranks[at]

        for at in sorted(everything, key=rank):
            if keeps and parts[at].slab_bytes <= left:
                left -= parts[at].slab_bytes
                chosen.add(at)
        units = _stream_units(parts, {*everything} - chosen, ring_depth, labels)
        if _slot_bytes(parts, units) <= unit_bytes:
            break
    return chosen, _join(parts, units, _slot_bytes(parts, units)) if labels else units


class SlabStreamHandle:
    """Streams a model until close(), which undoes everything."""

    def __init__(self, model, config: SlabStreamConfig, lib: V5Engine | None = None):
        remove_slabstream_offload(model)
        self.model, self.config, self.state = model, config, LifecycleState.ATTACHED
        self.backend, self.stats, self._arena = config.backend, None, None
        self._hooks, self._bindings = [], {}
        self._streamed = []  # slot, bindings, data to upload, encoded
        self._held, self._active = {}, {}  # blocks by slot
        try:
            self._attach(lib)
        except BaseException:
            self.close()
            raise

    def _attach(self, engine):
        config, model, blocks = self.config, self.model, {}
        for stage in discover_model_stages(model, explicit_attrs=config.block_list_attrs):
            for block in attrgetter(stage.path)(model):
                blocks.setdefault(id(block), (stage.path, block, _named(block)))
        blocks = [*blocks.values()]
        outside = _outside(model, blocks)
        owners = [(model, outside), *(entry[1:] for entry in blocks)]
        for owner, named in owners:
            for name, tensor in named.items():
                setters = _setters(owner, name, tensor)
                _require({f"cannot rebind {name}": setters})
                self._bindings.setdefault(id(tensor), _Binding(tensor)).setters += setters
        self.backend = _select_backend(config, engine, self._bindings.values())

        # Tensors outside the blocks, shared by blocks or in pinned adapters stay put.
        mode = config.micro_slab_mode
        if config.residency is ResidencyStrategy.MICRO_SLAB_SPLIT:
            mode = MicroSlabMode.ATTN_MLP_SPLIT
        splits = mode is MicroSlabMode.ATTN_MLP_SPLIT  # then children must not share tensors
        uses = Counter(key for _, named in owners for key, _ in {
            (id(tensor), splits and name.partition(".")[0]) for name, tensor in named.items()})
        pinned = dict.fromkeys([*map(id, outside.values()), *(k for k in uses if uses[k] > 1)])
        parts = []
        for position, (path, block, named) in enumerate(blocks):
            own = {name: tensor for name, tensor in named.items() if id(tensor) not in pinned}
            layout, _ = _plan(_facade(own), policy=config.lora_policy)
            pinned |= dict.fromkeys(id(tensor) for _, tensor in layout.pinned_adapters)
            order, found = {name: at for at, name in enumerate(own)}, []
            for role, part in partition_micro_slabs(layout, mode=mode):
                for target, tensors, size in _resolve_hook_targets(block, role, part, own, splits):
                    # Shared children, unlike the others, can run far apart: a norm, a projection.
                    names = tensors if role == "shared" else [item.name for item in part.slices]
                    if size:
                        found.append((min(map(order.get, names)), role, target, tensors, size))
            found.sort(key=itemgetter(0))
            nested = any(target is not block for _, _, target, *_ in found)
            parts += [_Part(position, target, role, tensors, size, path, nested and target is block)
                      for _, role, target, tensors, size in found]

        reserve = int(config.activation_reserve_gb * 2**30)
        encodes = config.residency is ResidencyStrategy.SELECTIVE_IXSB_V3
        slots = config.ring_depth * (1 + encodes)  # ring, then staging
        pinned_bytes = sum(_aligned(self._bindings[key].size) for key in pinned)
        room = int(config.vram_budget_gb * 2**30) - reserve - pinned_bytes
        resident, units = _choose_residents(parts, room, slots, config.residency, split_mode=mode)
        streamed = {*range(len(parts))} - resident
        resident_bytes, streamed_bytes = (
            sum(parts[at].slab_bytes for at in some) for some in (resident, streamed))
        slot_bytes = _slot_bytes(parts, units)
        offset = slots * slot_bytes
        planned = offset + pinned_bytes + resident_bytes
        self.stats = SlabStreamStats(
            resident_bytes, streamed_bytes, len({parts[at].block_pos for at in streamed}),
            planned + reserve,
            config.recommend(resident_bytes / max(1, resident_bytes + streamed_bytes)),
            slot_bytes=slot_bytes, streamed_slabs=len(units))
        self._arena = _ARENAS[self.backend](
            planned, config.ring_depth, slot_bytes, slots - config.ring_depth, engine)
        self.stats.ring_allocations += 1
        self.stats.frag_delta_bytes += self._arena.memory.nbytes - planned
        for key in pinned:
            binding = self._bindings[key]
            binding.view = _typed(self._arena.memory[offset:][:binding.size], binding.original)
            self._arena.place(offset, _raw_bytes(binding.tensor))
            _show([binding], "view")
            offset += _aligned(binding.size)
        for at in resident:
            slab_view, bindings = self._plan_map(parts[at].tensors, offset)
            self._arena.place(offset, slab_view)
            _show(bindings, "view")
            offset += slab_view.nbytes
        self._layout = parts, config, engine, encodes, slot_bytes
        self._partial, self._events = None, [] if splits else None  # Step 0 trace
        self._arrange(units)
        self._hook()
        self._targets = len(self._hooks) // 2
        if splits and units and _hookable(model):
            self._hooks += [model.register_forward_pre_hook(self._calibrate),
                            model.register_forward_hook(self._calibrate)]
        setattr(model, _HANDLE, self)

    @property
    def backend_active(self) -> ExecutionBackend:
        """The backend in use, which is not auto once attached."""
        return self.backend

    def _arrange(self, units):
        """Give each unit a slot of the ring, and pin its slab while host_pin_budget_gb lasts."""
        parts, config, engine, encodes, slot_bytes = self._layout
        self._units, self._streamed, self._held = units, [], {}
        pin_budget, pinned_used = int(config.host_pin_budget_gb * 2**30), 0
        slot, block, held = -1, None, None  # the slot that the block holds while its children run
        for unit in units:
            position, target, *_ = first = parts[unit[0]]
            slot = (slot + 1) % config.ring_depth
            if slot == held:  # also skipped by the next block, which is prefetched meanwhile
                slot = (slot + 1) % config.ring_depth
            if position != block:
                block, held = position, slot if first.has_child_hooks else None
            tensors = {name: tensor for at in unit for name, tensor in parts[at].tensors.items()}
            if encodes:
                data, bindings = self._map(tensors, slot * slot_bytes)
                payload = engine.encode_v3(data.view(np.uint16))
                encoded = payload.nbytes < data.nbytes
                if encoded:
                    data = payload.copy()  # release both the packed slab and encoder workspace
                del payload
            else:
                data, bindings = self._plan_map(tensors, slot * slot_bytes)
                encoded = False
            if pinned_used + data.nbytes <= pin_budget:
                staged = self._arena.pin(data)
                pinned_used += data.nbytes
            else:  # uploads go through the bounce buffer of the slot
                staged = self._arena.stage_unpinned(data)
            self._streamed.append((slot, bindings, staged, encoded))
            del data
        self.stats.host_pinned_bytes = pinned_used

    def _hook(self, events=()):
        """Hook all children, or the ends of a unit that ran in one go."""
        parts, hooks, calibrated = self._layout[0], self._hooks, self._events is None
        enter, leave = (self._enter, self._leave) if calibrated else [self._visit] * 2
        for number, unit in enumerate(self._units):
            if parts[unit[0]].has_child_hooks:
                unit = unit[:1]
            starts = ends = targets = {parts[at].hook_target for at in unit}
            ran = [child for child in events if child in targets]
            if (ran and events[events.index(ran[0]):][:len(ran)] == ran
                    and ran.count(ran[0]) == ran.count(ran[-1]) == 2):
                starts, ends = ({end, *targets - {*ran}} for end in (ran[0], ran[-1]))
            hooks += [child.register_forward_pre_hook(partial(enter, number)) for child in starts]
            hooks += [child.register_forward_hook(partial(leave, number)) for child in ends]

    def _visit(self, number, child, _, *output):
        """Enter or leave a unit with its child in Step 0."""
        if self._events and self._events[0] is child and not output:  # the model did not begin it
            self._calibrate()
            number *= self._events is not None  # else unit 0, as its new hooks miss this call
        if self._events is not None:
            self._events.append(child)
        (self._leave if output else self._enter)(number)

    def _calibrate(self, *called):
        """Order units as Step 0 ran them. Divide a block anew if its units mix."""
        events, parts, ranked = self._events, self._layout[0], []
        complete, raised = len({*events}) == self._targets, len(events) % 2
        blocks = {part.block_pos for part in parts if part.hook_target in events}
        if len(blocks) == 1 and not (called or complete or raised or len(events) > 99):
            return  # the block runs its first child again
        for number in [*self._active.values()]:
            self._leave(number)
        if len(called) == 2 or not called and (raised or not complete and events != self._partial):
            self._partial, self._events = events, [*called[:1]]
            return
        while self._hooks:
            self._hooks.pop().remove()
        children = [*events, *(part.hook_target for part in parts)]

        def when(unit):
            return min(children.index(parts[at].hook_target) for at in unit)

        for _, group in groupby(self._units, key=lambda unit: parts[unit[0]].block_pos):
            group = [*group]
            order = sorted(([at] for unit in group for at in unit), key=when)
            ran = [number for part in order if when(part) < len(events)
                   for number, unit in enumerate(group) if part[0] in unit]
            if ran != sorted(ran, key=ran.index):
                group = _join(parts, [sum(child, []) for _, child in groupby(order, key=when)],
                              self.stats.slot_bytes)
            # Idle units stay by their block.
            ranked += [(when(sum(group, [])), when(unit), unit) for unit in group]
        units = [unit for *_, unit in sorted(ranked)]
        if units != self._units:
            if self.backend is not ExecutionBackend.CPU_SIMULATED:
                self._arena.synchronize()  # copies may still read the slabs
            self._arrange(units)
            self.stats.streamed_slabs = len(units)
        self._events = None
        self._hook(events)
        for visit in (self._enter, self._leave) if called else ():
            visit(len(units) - 1)  # fill the ring for the next step

    def _map(self, tensors, offset):
        slab, layout = pack_mixed_block_layout(_facade(tensors), lora_policy=LoraPolicy.COPACKED)
        return slab, self._bind(tensors, layout, offset)

    def _plan_map(self, tensors, offset):
        layout, _ = _plan(_facade(tensors), policy=LoraPolicy.COPACKED)
        slices = tuple((item.byte_offset, item.byte_length, _raw_view(tensors[item.name]))
                       for item in layout.slices)
        return _ZeroCopySlab(layout.slab_bytes, slices), self._bind(tensors, layout, offset)

    def _bind(self, tensors, layout, offset):
        bindings = []
        for item in layout.slices:
            bindings.append(binding := self._bindings[id(tensors[item.name])])
            chunk = self._arena.memory[offset + item.byte_offset:][:item.byte_length]
            binding.view = _typed(chunk, binding.original)
        return bindings

    def _load(self, number):
        slot, _, data, encoded = self._streamed[number]
        if self._held.get(slot) == number:
            return
        if slot in self._active:  # its forward raised
            self._leave(self._active[slot])
        self._held.pop(slot, None)
        self._arena.upload(slot, data, encoded)
        self._held[slot] = number
        self.stats.uploaded_bytes += data.nbytes
        self.stats.slabs_streamed += 1
        self.state = LifecycleState.PRIMED

    def _enter(self, number, *_):
        """Bind a block to its slot before it runs, then fill the free slots ahead."""
        slot, bindings, *_ = self._streamed[number]
        self._load(number)
        self._arena.wait_ready(slot)
        self._active[slot] = number
        _show(bindings, "view")
        busy = set(self._active)
        for ahead in range(number + 1, number + self.config.ring_depth):
            ahead %= len(self._streamed)
            slot = self._streamed[ahead][0]
            if slot in busy:
                break
            busy.add(slot)
            self._load(ahead)

    def _leave(self, number, *_):
        slot, bindings, *_ = self._streamed[number]
        if self._active.get(slot) == number:
            del self._active[slot]
            _show(bindings, "original")
            self._arena.release(slot)

    def close(self) -> LifecycleState:
        """Remove the hooks, restore the tensors and free the arena. Safe to repeat."""
        while self._hooks:
            self._hooks.pop().remove()
        if self._arena is not None:
            self._arena.finish()
        _show(self._bindings.values(), "original")
        if getattr(self.model, _HANDLE, None) is self:
            delattr(self.model, _HANDLE)
        self._bindings, self._streamed, self._arena = {}, [], None
        self.state = closed = LifecycleState.CLOSED
        return closed


def apply_slabstream_offload(
    model, vram_budget_gb: float = 12.0, *, lib: V5Engine | None = None, **options,
) -> SlabStreamHandle:
    """Attach to a model on the host. The options are fields of SlabStreamConfig.

    cuda_native and selective_ixsb_v3 need lib=load_v5_engine(path).
    """
    return SlabStreamHandle(model, SlabStreamConfig(vram_budget_gb, **options), lib)


def discover_v5_cuda_engine(library_path=None) -> V5Engine | None:
    """Load libixs_v5_cuda.so from IXS_V5_CUDA_LIBRARY, the package or the build cache.

    Returns None if the first library found does not load or has no CUDA engine.
    """
    name = "libixs_v5_cuda.so"
    bundled = Path(__file__).resolve().parent / "_native" / name
    primary = Path(library_path or os.environ.get("IXS_V5_CUDA_LIBRARY", bundled) or bundled)
    cache, cached = Path(tempfile.gettempdir()) / "slabstream_v5_cache", []
    # Like build_v5_cuda_library, trust no cache that another user could have filled.
    if cache.is_dir() and not cache.is_symlink() and cache.lstat().st_uid == os.getuid():
        cached = sorted(cache.glob(f"*/{name}"), key=lambda path: -path.stat().st_mtime)
    for path in (primary, bundled, *cached):
        if path.is_file():
            try:
                engine = load_v5_engine(path)
            except (OSError, SlabAbiError):  # no CUDA runtime to link to, or another ABI
                return None
            return engine if hasattr(engine.library, "ixs_cuda_engine_attach") else None
    return None


def remove_slabstream_offload(target) ->LifecycleState:
    """Close a handle, or the one attached to a model, if any."""
    handle = target if isinstance(target, SlabStreamHandle) else getattr(target, _HANDLE, None)
    return LifecycleState.CLOSED if handle is None else handle.close()
