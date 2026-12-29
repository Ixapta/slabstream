"""Bit-exact slab codecs and the reference block forward they are judged against.

LOSSLESS_BF16 reproduces the original BF16 weights with 0-bit error. PACKED_NF4
and PACKED_INT4 are LOSSY relative to the original BF16 weights: their 0-bit claim
covers only the packed uint8 codes, the uint16 scales and the deterministic BF16
slab dequantized from them.

Payload byte layout, version 1, little-endian. Header descriptor, 64 bytes::

    0   char[4]  magic "IXSB"
    4   uint16   version (1)
    6   uint16   codec id: 0 LOSSLESS_BF16, 1 PACKED_NF4, 2 PACKED_INT4
    8   uint64   element count N (N >= 1)
    16  uint64   total payload bytes, header included
    24  uint64   lossless: exponent stream length in bits; packed: group size 64
    32  uint64   section offsets [4], bytes from payload start, unused = 0

Sections are contiguous, unpadded and in this order; other offsets are malformed.
Lossless sections, with C = ceil(N / 4096) chunks::

    S0  uint8[256]     canonical code length per exponent (0 = unused, max 16)
    S1  record[C]      72 bytes: uint64 bit_offset, uint16 lane_offset[32]
    S2  uint32[W + 1]  exponent stream, W = ceil(bits / 32), then a zero guard
    S3  uint8[N]       (sign << 7) | mantissa, stored verbatim

* Lane i of chunk c holds up to 128 elements from 4096*c + 128*i, clipped to N,
  without padding between lanes. bit_offset counts from payload bit 0, so chunk 0
  has 8 * S2; lane_offset is relative to its chunk. Empty lanes start at the end
  of the stream.
* Stream bit k is bit 31 - (k % 32) of word k / 32, so codes are read most
  significant bit first. Unused trailing bits are zero.
* Codes are ordered by (length, symbol), with first[1] = 0 and
  first[l + 1] = (first[l] + count[l]) << 1. The code is complete, except that a
  lone distinct symbol gets the 1-bit code 0.

Packed 4-bit sections, with G = ceil(N / 64) groups::

    S0  uint16[G]           BF16 scale per group, finite and with sign bit clear
    S1  uint8[ceil(N / 2)]  two codes per byte, low nibble first, spare nibble 0

* scale = largest magnitude in the group, which is an exact BF16 value.
* code: start from the code whose codebook entry is 0.0, scan codes 0..15 and
  take a code only when abs(double(codebook) * double(scale) - double(x)) is
  strictly smaller than the best so far.
* value = codebook[code] * scale as one FP32 multiply, then round to nearest even
  to BF16. The codebook follows from the codec id and is not stored.

Structural damage raises SlabFormatError. There is no checksum: a changed mantissa
byte or scale is a different valid payload, so check content with a SHA-256 digest.
"""

from __future__ import annotations

import math
import struct
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from functools import partial
from typing import NamedTuple

import numpy as np

MAGIC = b"IXSB"
FORMAT_VERSION = 1
HEADER_STRUCT = struct.Struct("<4sHHQQQ4Q")
HEADER_BYTES = HEADER_STRUCT.size
MAX_CODE_BITS = 16
LANES_PER_CHUNK = 32
LANE_ELEMENTS = 128
CHUNK_ELEMENTS = LANES_PER_CHUNK * LANE_ELEMENTS
GROUP_ELEMENTS = 64
CHUNK_RECORD = np.dtype([("bit_offset", "<u8"), ("lane_offset", "<u2", (LANES_PER_CHUNK,))])
RMS_EPS = np.float32(1e-6)
Layout = tuple[tuple[int, int, int, int], int]


class SlabFormatError(ValueError):
    """A payload, tensor or block shape violates the slab format."""


class CodecMode(StrEnum):
    LOSSLESS_BF16 = "lossless_bf16"
    PACKED_NF4 = "packed_nf4"
    PACKED_INT4 = "packed_int4"


# The only difference between the packed modes.
PACKED_CODEBOOKS: Mapping[CodecMode, np.ndarray] = {
    CodecMode.PACKED_NF4: np.array([
        -1.0, -0.6961928009986877, -0.5250730514526367, -0.39491748809814453,
        -0.28444138169288635, -0.18477343022823334, -0.09105003625154495, 0.0,
        0.07958029955625534, 0.16093020141124725, 0.24611230194568634, 0.33791524171829224,
        0.44070982933044434, 0.5626170039176941, 0.7229568362236023, 1.0,
    ], dtype=np.float32),
    CodecMode.PACKED_INT4: np.array([k / 7.0 for k in range(-8, 8)], dtype=np.float32),
}


@dataclass(frozen=True)
class SlabHeader:
    mode: CodecMode
    element_count: int
    aux: int
    sections: tuple[int, int, int, int]


@dataclass(frozen=True)
class Packed4Fields:
    """Contents of a packed payload: the only data its exactness claim covers."""

    mode: CodecMode
    element_count: int
    codes: np.ndarray
    scales: np.ndarray


def _require(condition: object, message: str) -> None:
    if not condition:
        raise SlabFormatError(message)


def _as_bf16_bits(bits: np.ndarray) -> np.ndarray:
    array = np.asarray(bits)
    _require(array.dtype == np.uint16, "BF16 tensors must be raw uint16 bit patterns")
    _require(array.size > 0, "a slab must hold at least one element")
    return array.flatten()


def bf16_to_fp32(bits: np.ndarray) -> np.ndarray:
    """Widen raw BF16 patterns to FP32; exact for every pattern."""
    return (bits.astype(np.uint32) << np.uint32(16)).view(np.float32)


def fp32_to_bf16(values: np.ndarray) -> np.ndarray:
    """Round FP32 to BF16 bits, nearest even; NaN stays NaN and is made quiet."""
    raw = np.array(values, dtype=np.float32, order="C", copy=True).view(np.uint32)
    top = raw >> np.uint32(16)
    rounded = (raw + np.uint32(0x7FFF) + (top & np.uint32(1))) >> np.uint32(16)
    is_nan = (raw & np.uint32(0x7FFFFFFF)) > np.uint32(0x7F800000)
    return np.where(is_nan, top | np.uint32(0x0040), rounded).astype(np.uint16)


def count_differing_bits(left: np.ndarray, right: np.ndarray) -> int:
    """Hamming distance between equally shaped arrays of one dtype, NaN included."""
    _require(left.shape == right.shape and left.dtype == right.dtype, "bit views differ in shape")
    a, b = (np.frombuffer(side.tobytes(), np.uint8) for side in (left, right))
    return int(np.bitwise_count(a ^ b).sum(dtype=np.int64))


def _pack_header(mode: CodecMode, count: int, aux: int) -> bytes:
    spec = CODECS[mode]
    sections, total = spec.layout(count, aux)
    return HEADER_STRUCT.pack(MAGIC, FORMAT_VERSION, spec.codec_id, count, total, aux, *sections)


def parse_header(payload: bytes) -> SlabHeader:
    """Validate the header descriptor, including every section offset."""
    _require(len(payload) >= HEADER_BYTES, "payload is shorter than its header")
    magic, version, codec_id, count, total, aux, *sections = HEADER_STRUCT.unpack_from(payload)
    _require(magic == MAGIC, "bad magic")
    _require(version == FORMAT_VERSION and codec_id in _MODE_BY_ID, "unknown version or codec")
    _require(count >= 1, "element count must be positive")
    mode = _MODE_BY_ID[codec_id]
    expected, expected_total = CODECS[mode].layout(count, aux)
    _require(tuple(sections) == expected, "section offset out of range")
    _require(len(payload) == total == expected_total, "payload size does not match its header")
    return SlabHeader(mode, count, aux, expected)


def _lossless_layout(count: int, bits: int) -> Layout:
    records = HEADER_BYTES + 256
    stream = records + -(-count // CHUNK_ELEMENTS) * CHUNK_RECORD.itemsize
    verbatim = stream + 4 * (-(-bits // 32) + 1)
    return (HEADER_BYTES, records, stream, verbatim), verbatim + count


def _packed_layout(count: int, group: int) -> Layout:
    _require(group == GROUP_ELEMENTS, f"unsupported group size {group}")
    codes = HEADER_BYTES + 2 * -(-count // GROUP_ELEMENTS)
    return (HEADER_BYTES, codes, 0, 0), codes + (count + 1) // 2


class CanonicalTables(NamedTuple):
    """first_code and symbol_offset are indexed by code length 0..16."""

    first_code: np.ndarray
    symbol_offset: np.ndarray
    symbols: np.ndarray
    limits: np.ndarray


def limited_code_lengths(frequencies: Sequence[int]) -> np.ndarray:
    """Optimal prefix code lengths of at most 16 bits, by package-merge."""
    lengths = np.zeros(256, dtype=np.uint8)
    coins = sorted((f, (s,)) for s, f in enumerate(frequencies) if f > 0)
    if len(coins) == 1:
        lengths[coins[0][1][0]] = 1
        return lengths
    level = coins
    for _ in range(MAX_CODE_BITS - 1):
        packages = [(a[0] + b[0], a[1] + b[1]) for a, b in zip(level[::2], level[1::2])]
        level = sorted(coins + packages, key=lambda item: item[0])
    for _, members in level[: 2 * len(coins) - 2]:
        np.add.at(lengths, list(members), 1)
    return lengths


def canonical_tables(lengths: np.ndarray) -> CanonicalTables:
    """Build first-code and offset tables, rejecting lengths that form no code."""
    _require(int(lengths.max()) <= MAX_CODE_BITS, "code length exceeds 16 bits")
    counts = np.bincount(lengths, minlength=MAX_CODE_BITS + 1).astype(np.int64)
    counts[0] = 0
    unused_bits = MAX_CODE_BITS - np.arange(MAX_CODE_BITS + 1)
    complete = int((counts << unused_bits).sum()) == 1 << MAX_CODE_BITS
    lone_symbol = int(counts.sum()) == 1 and int(counts[1]) == 1
    _require(complete or lone_symbol, "code table is not a complete prefix code")
    first = np.zeros(MAX_CODE_BITS + 1, dtype=np.int64)
    for length in range(2, MAX_CODE_BITS + 1):
        first[length] = (first[length - 1] + counts[length - 1]) << 1
    order = np.argsort(lengths, kind="stable")
    # A left-aligned 16-bit window below limits[l - 1] holds a code of length <= l.
    return CanonicalTables(
        first, np.cumsum(counts) - counts, order[lengths[order] > 0].astype(np.uint8),
        ((first + counts) << unused_bits)[1:],
    )


def encode_bf16_lossless(bf16_bits: np.ndarray) -> bytes:
    """Encode raw BF16 patterns; the payload decodes to them with 0-bit error."""
    bits = _as_bf16_bits(bf16_bits)
    exponent = (bits >> 7) & 0xFF
    verbatim = (((bits >> 8) & 0x80) | (bits & 0x7F)).astype(np.uint8)
    lengths = limited_code_lengths(np.bincount(exponent, minlength=256).tolist())
    tables = canonical_tables(lengths)
    used = lengths[tables.symbols].astype(np.int64)
    codes = np.zeros(256, dtype=np.uint64)
    codes[tables.symbols] = tables.first_code[used] + np.arange(used.size) - (
        tables.symbol_offset[used]
    )

    width = lengths[exponent].astype(np.int64)
    ends = np.cumsum(width)
    starts = ends - width
    total_bits = int(ends[-1])
    # Each code touches at most two words. Codes never overlap, so summing their
    # shifted values is a bitwise OR, and every sum stays below 2**32.
    shifted = codes[exponent] << (64 - (starts & 31) - width).astype(np.uint64)
    word = starts >> 5
    size = -(-total_bits // 32) + 2
    high = np.bincount(word, (shifted >> np.uint64(32)).astype(np.float64), size)
    low = np.bincount(word + 1, (shifted & np.uint64(0xFFFFFFFF)).astype(np.float64), size)
    stream = (high + low)[:-1].astype("<u4")

    header = _pack_header(CodecMode.LOSSLESS_BF16, bits.size, total_bits)
    records = np.zeros(-(-bits.size // CHUNK_ELEMENTS), dtype=CHUNK_RECORD)
    lanes = np.full(records.size * LANES_PER_CHUNK, total_bits, dtype=np.int64)
    lanes[: -(-bits.size // LANE_ELEMENTS)] = starts[::LANE_ELEMENTS]
    lanes = lanes.reshape(-1, LANES_PER_CHUNK)
    records["bit_offset"] = lanes[:, 0] + 8 * _lossless_layout(bits.size, total_bits)[0][2]
    records["lane_offset"] = lanes - lanes[:, :1]
    return header + b"".join(p.tobytes() for p in (lengths, records, stream, verbatim))


def _lane_bounds(records: np.ndarray, base: int, bits: int) -> tuple[np.ndarray, np.ndarray]:
    chunk = records["bit_offset"]
    in_range = (chunk >= np.uint64(base)) & (chunk <= np.uint64(base + bits))
    _require(in_range.all(), "chunk bit offset out of range")
    lanes = records["lane_offset"].astype(np.int64)
    starts = (chunk.astype(np.int64)[:, None] - base + lanes).reshape(-1)
    ends = np.append(starts[1:], bits)
    _require(starts[0] == 0, "first lane does not start the exponent stream")
    monotonic = (lanes[:, 0] == 0).all() and (starts <= ends).all()
    _require(monotonic, "lane offsets are inconsistent")
    return starts, ends


def decode_bf16_lossless(payload: bytes) -> np.ndarray:
    """Decode a lossless payload to the original raw BF16 patterns."""
    header = parse_header(payload)
    _require(header.mode is CodecMode.LOSSLESS_BF16, "payload is not lossless BF16")
    count, bits = header.element_count, header.aux
    table_at, record_at, stream_at, verbatim_at = header.sections
    tables = canonical_tables(np.frombuffer(payload, np.uint8, 256, table_at))
    records = np.frombuffer(payload, CHUNK_RECORD, -(-count // CHUNK_ELEMENTS), record_at)
    position, lane_end = _lane_bounds(records, 8 * stream_at, bits)

    word_count = (verbatim_at - stream_at) // 4
    words = np.frombuffer(payload, "<u4", word_count, stream_at).astype(np.uint64)
    _require(words.size > 1, "exponent stream is empty")
    spare = 32 * (word_count - 1) - bits
    _require(words[-1] == 0 and int(words[-2]) & ((1 << spare) - 1) == 0, "stream padding not zero")
    windows = (words[:-1] << np.uint64(32)) | words[1:]

    lane_sizes = np.clip(count - np.arange(position.size) * LANE_ELEMENTS, 0, LANE_ELEMENTS)
    exponents = np.zeros((position.size, LANE_ELEMENTS), dtype=np.uint8)
    for step in range(min(count, LANE_ELEMENTS)):
        active = int(np.count_nonzero(lane_sizes > step))
        at = position[:active]
        _require((at < lane_end[:active]).all(), "lane runs past the next lane offset")
        shift = (48 - (at & 31)).astype(np.uint64)
        window = ((windows[at >> 5] >> shift) & np.uint64(0xFFFF)).astype(np.int64)
        length = np.searchsorted(tables.limits, window, side="right") + 1
        _require((length <= MAX_CODE_BITS).all(), "bit pattern is not a valid code")
        rank = (window >> (MAX_CODE_BITS - length)) - tables.first_code[length]
        exponents[:active, step] = tables.symbols[rank + tables.symbol_offset[length]]
        position[:active] = at + length
    _require(np.array_equal(position, lane_end), "lane does not end at the next lane offset")

    exponent = exponents.reshape(-1)[:count].astype(np.uint16)
    verbatim = np.frombuffer(payload, np.uint8, count, verbatim_at).astype(np.uint16)
    return ((verbatim & 0x80) << 8) | (exponent << 7) | (verbatim & 0x7F)


def quantize_packed4(bf16_bits: np.ndarray, mode: CodecMode) -> Packed4Fields:
    """Quantize BF16 weights to 4-bit codes. This step is lossy."""
    _require(mode in PACKED_CODEBOOKS, f"{mode} is not a packed 4-bit mode")
    bits = _as_bf16_bits(bf16_bits)
    _require(((bits & 0x7F80) != 0x7F80).all(), "quantizer input is not finite")
    groups = -(-bits.size // GROUP_ELEMENTS)
    grouped = np.pad(bits, (0, groups * GROUP_ELEMENTS - bits.size)).reshape(groups, -1)
    scales = (grouped & 0x7FFF).max(axis=1)

    codebook = PACKED_CODEBOOKS[mode].astype(np.float64)
    scale = bf16_to_fp32(scales).astype(np.float64)[:, None]
    target = bf16_to_fp32(grouped).astype(np.float64)
    nearest = np.full(grouped.shape, np.flatnonzero(codebook == 0.0)[0], dtype=np.uint8)
    best = np.abs(target)
    for code, level in enumerate(codebook):
        distance = np.abs(level * scale - target)
        closer = distance < best
        nearest[closer] = code
        best = np.where(closer, distance, best)
    nibbles = np.pad(nearest.reshape(-1)[: bits.size], (0, bits.size & 1))
    return Packed4Fields(mode, bits.size, nibbles[0::2] | (nibbles[1::2] << 4), scales)


def dequantize_packed4(fields: Packed4Fields) -> np.ndarray:
    """One FP32 multiply per element, then round to nearest even BF16."""
    count = fields.element_count
    nibbles = np.stack((fields.codes & 0x0F, fields.codes >> 4), axis=1).reshape(-1)[:count]
    scales = np.repeat(bf16_to_fp32(fields.scales), GROUP_ELEMENTS)[:count]
    with np.errstate(over="ignore", under="ignore"):
        return fp32_to_bf16(PACKED_CODEBOOKS[fields.mode][nibbles] * scales)


def unpack_fields(payload: bytes) -> Packed4Fields:
    """Recover the exact codes and scales stored in a packed payload."""
    header = parse_header(payload)
    _require(header.mode in PACKED_CODEBOOKS, "payload is not packed 4-bit")
    count = header.element_count
    scales_at, codes_at = header.sections[:2]
    scales = np.frombuffer(payload, "<u2", -(-count // GROUP_ELEMENTS), scales_at)
    codes = np.frombuffer(payload, np.uint8, (count + 1) // 2, codes_at).copy()
    _require((scales < 0x7F80).all(), "group scale is negative or not finite")
    _require(count % 2 == 0 or codes[-1] >> 4 == 0, "spare nibble is not zero")
    return Packed4Fields(header.mode, count, codes, scales.astype(np.uint16))


def encode_packed4(bf16_bits: np.ndarray, mode: CodecMode) -> bytes:
    """Quantize and pack; the result is lossy relative to the BF16 input."""
    fields = quantize_packed4(bf16_bits, mode)
    header = _pack_header(mode, fields.element_count, GROUP_ELEMENTS)
    return header + fields.scales.astype("<u2").tobytes() + fields.codes.tobytes()


def decode_packed4(payload: bytes) -> np.ndarray:
    """Dequantize a packed payload to its deterministic BF16 slab."""
    return dequantize_packed4(unpack_fields(payload))


@dataclass(frozen=True)
class CodecSpec:
    codec_id: int
    encode: Callable[[np.ndarray], bytes]
    decode: Callable[[bytes], np.ndarray]
    layout: Callable[[int, int], Layout]
    exactness_claim: str


CODECS: Mapping[CodecMode, CodecSpec] = {
    CodecMode.LOSSLESS_BF16: CodecSpec(
        0, encode_bf16_lossless, decode_bf16_lossless, _lossless_layout,
        "0-bit error relative to the original BF16 weights.",
    ),
    **{mode: CodecSpec(
        codec_id, partial(encode_packed4, mode=mode), decode_packed4, _packed_layout,
        "Lossy relative to the original BF16 weights; 0-bit error covers only the packed "
        "uint8 codes, uint16 scales and the dequantized BF16 slab.",
    ) for codec_id, mode in enumerate(PACKED_CODEBOOKS, 1)},
}
_MODE_BY_ID = {spec.codec_id: mode for mode, spec in CODECS.items()}


def encode_slab(bf16_bits: np.ndarray, mode: CodecMode) -> bytes:
    return CODECS[mode].encode(bf16_bits)


def decode_slab(payload: bytes) -> np.ndarray:
    return CODECS[parse_header(payload).mode].decode(payload)


@dataclass(frozen=True)
class EncodingReport:
    mode: CodecMode
    ratio: float
    exactness_claim: str


def describe_payload(payload: bytes) -> EncodingReport:
    """Report the size ratio to raw BF16, including all overhead, and what is exact."""
    header = parse_header(payload)
    return EncodingReport(
        header.mode, len(payload) / (2 * header.element_count), CODECS[header.mode].exactness_claim,
    )


@dataclass(frozen=True)
class BlockShape:
    """Full inner width with tiled output features.

    A block slab is the concatenation of input_norm[width], projection[tile, width],
    ffn_norm[width], ffn_up[2 * ffn_tile, width] and ffn_down[tile, ffn_tile].
    """

    width: int
    tile: int
    ffn_tile: int

    @property
    def tensor_shapes(self) -> tuple[tuple[int, int], ...]:
        return (
            (1, self.width), (self.tile, self.width), (1, self.width),
            (2 * self.ffn_tile, self.width), (self.tile, self.ffn_tile),
        )

    @property
    def elements(self) -> int:
        return sum(rows * cols for rows, cols in self.tensor_shapes)


def _ordered_matmul(inputs: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """inputs[t, k] * weights[o, k] summed in FP32 over k = 0, 1, ... on C-contiguous copies."""
    total = np.zeros((inputs.shape[0], weights.shape[0]), dtype=np.float32)
    for left, right in zip(inputs.T.copy(), weights.T.copy()):
        total += left[:, None] * right
    return total


def _rms_norm(inputs: np.ndarray, gain: np.ndarray) -> np.ndarray:
    total = np.zeros(inputs.shape[0], dtype=np.float32)
    for column in inputs.T.copy():
        total += column * column
    rms = np.sqrt(total / np.float32(inputs.shape[1]) + RMS_EPS)
    return inputs / rms[:, None] * gain


def _gelu(values: np.ndarray) -> np.ndarray:
    exact = [0.5 * v * (1.0 + math.erf(v / math.sqrt(2.0))) for v in values.reshape(-1).tolist()]
    return np.array(exact, dtype=np.float32).reshape(values.shape)


def reference_block_forward(
    hidden: np.ndarray, weight_bits: np.ndarray, shape: BlockShape
) -> np.ndarray:
    """RMSNorm, projection, residual, RMSNorm, GEGLU, residual in ordered FP32, no BLAS."""
    _require(hidden.ndim == 2 and hidden.shape[1] == shape.width, "hidden width mismatch")
    _require(hidden.dtype == np.float32, "hidden states must be FP32")
    bits = _as_bf16_bits(weight_bits)
    _require(bits.size == shape.elements, "weight slab does not match the block shape")
    cuts = np.cumsum([rows * cols for rows, cols in shape.tensor_shapes])[:-1]
    input_norm, projection, ffn_norm, ffn_up, ffn_down = (
        part.reshape(dims) for part, dims in zip(np.split(bf16_to_fp32(bits), cuts),
                                                 shape.tensor_shapes)
    )
    state = hidden.copy()
    state[:, : shape.tile] += _ordered_matmul(_rms_norm(state, input_norm), projection)
    gated = _ordered_matmul(_rms_norm(state, ffn_norm), ffn_up)
    activated = gated[:, : shape.ffn_tile] * _gelu(gated[:, shape.ffn_tile :])
    state[:, : shape.tile] += _ordered_matmul(activated, ffn_down)
    return state


class SlabRing:
    """Fixed BF16 slots that successive blocks overwrite in turn."""

    def __init__(self, depth: int, elements: int) -> None:
        _require(depth >= 1, "ring depth must be positive")
        self.slots = np.zeros((depth, elements), dtype=np.uint16)
        self.loads = 0

    def load(self, tiles: Sequence[bytes]) -> np.ndarray:
        """Decode one block into the next slot; a rejected block changes nothing."""
        decoded = np.concatenate([decode_slab(tile) for tile in tiles])
        slab = self.slots[self.loads % len(self.slots)]
        _require(decoded.size == slab.size, "tiles do not fill the slab")
        slab[:] = decoded
        self.loads += 1
        return slab


def streamed_forward(
    hidden: np.ndarray, block_payloads: Iterable[Sequence[bytes]], shape: BlockShape,
    ring: SlabRing,
) -> np.ndarray:
    """Run blocks from encoded sub-block tiles through a static slab ring."""
    state = hidden
    for tiles in block_payloads:
        state = reference_block_forward(state, ring.load(tiles), shape)
    return state


@dataclass(frozen=True)
class ForwardParityReport:
    mode: CodecMode
    differing_bits: int
    differing_weight_bits: int
    exactness_claim: str


def verify_forward_parity(
    hidden: np.ndarray, resident_bits: np.ndarray, streamed_bits: np.ndarray, shape: BlockShape,
    mode: CodecMode,
) -> ForwardParityReport:
    """Compare two forwards bit by bit; aliased slabs would make parity vacuous.

    For packed modes ``resident_bits`` is the dequantized slab, not the original.
    """
    _require(not np.shares_memory(resident_bits, streamed_bits), "slabs share memory")
    resident = reference_block_forward(hidden, resident_bits, shape)
    streamed = reference_block_forward(hidden, streamed_bits, shape)
    return ForwardParityReport(
        mode, count_differing_bits(resident, streamed),
        count_differing_bits(resident_bits, streamed_bits), CODECS[mode].exactness_claim,
    )
