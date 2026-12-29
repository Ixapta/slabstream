"""Typed ctypes bridge to the native slab engine, and its checks against the oracle."""

import ctypes
from collections import deque
from collections.abc import Sequence
from ctypes import POINTER, c_int32, c_uint8, c_uint16, c_uint32, c_uint64, c_void_p
from enum import IntEnum
from pathlib import Path
from typing import NamedTuple

import numpy as np

from slabstream.slab_oracle import (
    CODECS, CodecMode, count_differing_bits, decode_slab, parse_header,
)

ABI_VERSION = 1

SlabStatus = IntEnum("SlabStatus", (
    "OK ARGUMENT SIZE HEADER CODE_TABLE OFFSET STREAM VALUE CAPACITY ALIAS ALLOCATION TRANSITION"
), start=0)
SlotState = IntEnum("SlotState", "FREE TRANSFERRING DECODING READY IN_USE", start=0)


class SlabAbiError(RuntimeError):
    """The ABI differs, or a native call returned an error status."""


def _struct(name: str, *fields: tuple[str, type]) -> type[ctypes.Structure]:
    layout = [(field, kind) for names, kind in fields for field in names.split()]
    return type(name, (ctypes.Structure,), {"_fields_": layout})


CanonicalTables = _struct(
    "CanonicalTables", ("first_code symbol_offset limit", c_uint32 * 17),
    ("symbols", c_uint8 * 256),
)
Bf16Unpack = _struct("Bf16Unpack", (
    "element_count chunk_count stream_bits stream_bit_base records_address stream_address "
    "verbatim_address tables_address slab_address status_address", c_uint64,
))
Packed4Unpack = _struct("Packed4Unpack", (
    "element_count group_count scales_address codes_address slab_address status_address", c_uint64,
), ("codebook_bits", c_uint32 * 16))
SlabRingArena = _struct(
    "SlabRingArena", ("base_address slab_bytes slab_stride", c_uint64),
    ("ring_depth slab_alignment", c_uint32),
)
StreamState = _struct(
    "StreamState", ("arena", SlabRingArena), ("acquired", c_uint64), ("slot_state", c_uint32 * 4),
)
_BOUND = (CanonicalTables, Bf16Unpack, Packed4Unpack, SlabRingArena, StreamState)

_STATE = POINTER(StreamState)
_OUT32, _OUT64 = POINTER(c_uint32), POINTER(c_uint64)
_PAYLOAD = (c_void_p, c_uint64)
_SIGNATURES = {
    "ixs_abi_version": (c_uint32, ()),
    "ixs_struct_sizes": (None, (_OUT32,)),
    "ixs_arena_counters": (None, (_OUT64, _OUT64)),
    "ixs_describe": (c_int32, (*_PAYLOAD, c_uint64, *map(POINTER, _BOUND[:3]))),
    "ixs_decode": (c_int32, (*_PAYLOAD, c_void_p, c_uint64)),
    "ixs_pack4": (c_int32, (*_PAYLOAD, c_uint32, *_PAYLOAD, _OUT64)),
    "ixs_arena_create": (c_int32, (c_uint64, c_uint32, _STATE)),
    "ixs_arena_destroy": (c_int32, (_STATE,)),
    "ixs_ring_acquire": (c_int32, (_STATE, _OUT32, _OUT64)),
    "ixs_ring_transition": (c_int32, (_STATE, c_uint32, c_uint32)),
    "ixs_ring_decode": (c_int32, (_STATE, c_uint32, *_PAYLOAD)),
}


def _check(status: int) -> None:
    if status != SlabStatus.OK:
        raise SlabAbiError(f"native status {SlabStatus(status).name}")


class NativeEngine(NamedTuple):
    library: ctypes.CDLL
    abi_version: int
    struct_sizes: tuple[int, ...]

    def decode_into(self, payload: bytes, slab: np.ndarray) -> SlabStatus:
        """Decode into a contiguous uint16 array and return the native status."""
        if slab.dtype != np.uint16 or not (slab.flags.c_contiguous and slab.flags.writeable):
            raise SlabAbiError("the slab must be a writable contiguous uint16 array")
        return SlabStatus(
            self.library.ixs_decode(payload, len(payload), slab.ctypes.data, slab.size))

    def decode(self, payload: bytes) -> np.ndarray:
        slab = np.zeros(parse_header(payload).element_count, np.uint16)
        _check(self.decode_into(payload, slab))
        return slab

    def pack4(self, bits: np.ndarray, mode: CodecMode) -> bytes:
        source, written = np.ascontiguousarray(bits, np.uint16), c_uint64()
        payload = np.zeros(source.size + 128, np.uint8)
        _check(self.library.ixs_pack4(
            source.ctypes.data, source.size, CODECS[mode].codec_id, payload.ctypes.data,
            payload.size, written,
        ))
        return payload[:written.value].tobytes()

    def arena_counters(self) -> np.ndarray:
        allocations, releases = c_uint64(), c_uint64()
        self.library.ixs_arena_counters(allocations, releases)
        return np.array([allocations.value, releases.value])


def load_native_engine(library_path: Path) -> NativeEngine:
    """Bind the library and refuse one whose ABI version or struct sizes differ."""
    library = ctypes.CDLL(str(library_path))
    for name, (restype, argtypes) in _SIGNATURES.items():
        function = getattr(library, name)
        function.restype, function.argtypes = restype, argtypes
    sizes = (c_uint32 * 7)()
    library.ixs_struct_sizes(sizes)
    engine = NativeEngine(library, library.ixs_abi_version(), tuple(sizes))
    expected = (64, 72, *map(ctypes.sizeof, _BOUND))  # after the header and chunk record
    if (engine.abi_version, engine.struct_sizes) != (ABI_VERSION, expected):
        raise SlabAbiError(f"ABI {engine.abi_version} with struct sizes {engine.struct_sizes}")
    return engine


class ParityReport(NamedTuple):
    element_count: int
    differing_bits: int


def verify_native_parity(payload: bytes, native_bits: np.ndarray) -> ParityReport:
    """Count the bits in which a native decode of payload differs from the oracle's."""
    return ParityReport(native_bits.size, count_differing_bits(decode_slab(payload), native_bits))


class AddressReport(NamedTuple):
    addresses: tuple[int, ...]
    allocation_count: int
    release_count: int
    differing_bits: int


def verify_address_invariance(
    engine: NativeEngine, payloads: Sequence[bytes], ring_depth: int, steps: int = 3,
) -> AddressReport:
    """Stream every block of every step through one ring and record each slab address.

    A slab is compared with the oracle only when used, after the next blocks are loaded.
    """
    if steps < 3 or len(payloads) < 40:
        raise SlabAbiError("replay needs at least 3 steps of 40 blocks")
    native, state = engine.library, StreamState()
    blocks = [(payload, decode_slab(payload)) for payload in payloads]
    before = engine.arena_counters()
    _check(native.ixs_arena_create(2 * max(bits.size for _, bits in blocks), ring_depth, state))
    in_flight: deque[tuple[int, int, np.ndarray]] = deque()

    def use_oldest() -> int:
        slot, address, bits = in_flight.popleft()
        _check(native.ixs_ring_transition(state, slot, SlotState.IN_USE))
        slab = np.frombuffer((c_uint16 * bits.size).from_address(address), np.uint16)
        differing = count_differing_bits(slab, bits)
        _check(native.ixs_ring_transition(state, slot, SlotState.FREE))
        return differing

    addresses, differing_bits = [], 0
    for payload, bits in blocks * steps:
        if len(in_flight) == ring_depth:
            differing_bits += use_oldest()
        slot, address = c_uint32(), c_uint64()
        _check(native.ixs_ring_acquire(state, slot, address))
        _check(native.ixs_ring_transition(state, slot, SlotState.DECODING))
        _check(native.ixs_ring_decode(state, slot, payload, len(payload)))
        addresses.append(address.value)
        in_flight.append((slot.value, address.value, bits))
    while in_flight:
        differing_bits += use_oldest()
    _check(native.ixs_arena_destroy(state))
    allocations, releases = (engine.arena_counters() - before).tolist()
    return AddressReport(tuple(addresses), allocations, releases, differing_bits)
