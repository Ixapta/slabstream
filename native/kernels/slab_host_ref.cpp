// Bounds-checked host reference for the slab codecs, and the slab ring arena. It
// accepts exactly the payloads that slab_oracle.py accepts.
#include <algorithm>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstdlib>

#include "ixapta_slabstream.h"

static_assert(std::endian::native == std::endian::little);

#define IXS_TRY(step)                                  \
  if (const int32_t failed = (step); failed != IXS_OK) \
  return failed

namespace {

using u32 = uint32_t;
using u64 = uint64_t;

constexpr u64 kMaxBytes = u64{1} << 48; // keeps bit counts far from overflow
constexpr u32 kFiniteLimit = 0x7F80;
constexpr float kNf4Codebook[16] = {
  -1.0F, -0.696192801F, -0.525073051F, -0.394917488F, -0.284441382F, -0.18477343F,
  -0.0910500363F, 0.0F, 0.0795802996F, 0.160930201F, 0.246112302F, 0.337915242F,
  0.440709829F, 0.562617004F, 0.722956836F, 1.0F,
};

std::atomic<u64> g_allocations, g_releases;

u64 address_of(const void *pointer) { return reinterpret_cast<uintptr_t>(pointer); }

constexpr u64 ceil_div(u64 value, u64 divisor) { return (value + divisor - 1) / divisor; }

bool overlaps(const void *a, u64 a_bytes, const void *b, u64 b_bytes)
{
  return address_of(a) < address_of(b) + b_bytes && address_of(b) < address_of(a) + a_bytes;
}

float codebook_level(u32 codec_id, u32 code)
{
  return codec_id == IXS_PACKED_NF4 ? kNf4Codebook[code] : float((int(code) - 8) / 7.0);
}

// Section offsets and total size implied by the count and aux.
void fill_layout(IxsPayloadHeader &header)
{
  u64 *at = header.sections;
  at[0] = sizeof header;
  at[2] = at[3] = 0;
  if (header.codec_id == IXS_LOSSLESS_BF16) {
    at[1] = at[0] + 256;
    at[2] = at[1] + ceil_div(header.element_count, IXS_CHUNK_ELEMENTS) * sizeof(IxsChunkRecord);
    at[3] = at[2] + 4 * (ceil_div(header.aux, 32) + 1);
    header.total_bytes = at[3] + header.element_count;
  } else {
    at[1] = at[0] + 2 * ceil_div(header.element_count, IXS_GROUP_ELEMENTS);
    header.total_bytes = at[1] + ceil_div(header.element_count, 2);
  }
}

int32_t parse_header(const uint8_t *payload, u64 size, IxsPayloadHeader &header)
{
  if (payload == nullptr || address_of(payload) % 8 != 0 || size > kMaxBytes)
    return IXS_ERR_ARGUMENT;
  if (size < sizeof header)
    return IXS_ERR_SIZE;
  memcpy(&header, payload, sizeof header);
  if (header.magic != IXS_MAGIC || header.version != IXS_FORMAT_VERSION ||
      header.codec_id > IXS_PACKED_INT4 || header.element_count == 0)
    return IXS_ERR_HEADER;
  // Reject impossible counts before any offset arithmetic can overflow.
  if (header.element_count > 2 * size || header.aux > 8 * size)
    return IXS_ERR_SIZE;
  if (header.codec_id != IXS_LOSSLESS_BF16 && header.aux != IXS_GROUP_ELEMENTS)
    return IXS_ERR_HEADER;
  IxsPayloadHeader expected = header;
  fill_layout(expected);
  if (!std::equal(expected.sections, expected.sections + 4, header.sections))
    return IXS_ERR_HEADER;
  return size == header.total_bytes && size == expected.total_bytes ? IXS_OK : IXS_ERR_SIZE;
}

int32_t build_tables(const uint8_t *lengths, IxsCanonicalTables &tables)
{
  u32 counts[17] = {};
  for (int symbol = 0; symbol < 256; ++symbol) {
    if (lengths[symbol] > 16)
      return IXS_ERR_CODE_TABLE;
    ++counts[lengths[symbol]];
  }
  const bool lone_symbol = counts[0] == 255 && counts[1] == 1;
  counts[0] = 0;
  tables = {};
  u32 first = 0, offset = 0, filled = 0;
  for (u32 length = 1; length <= 16; ++length) {
    first = (first + counts[length - 1]) << 1;
    tables.first_code[length] = first;
    tables.symbol_offset[length] = offset;
    tables.limit[length] = (first + counts[length]) << (16 - length);
    filled += counts[length] << (16 - length);
    for (u32 symbol = 0; symbol < 256; ++symbol)
      if (lengths[symbol] == length)
        tables.symbols[offset++] = uint8_t(symbol);
  }
  return filled == 1U << 16 || lone_symbol ? IXS_OK : IXS_ERR_CODE_TABLE;
}

// Lanes must cover the stream in order; that also keeps every position in range.
int32_t check_lanes(const IxsBf16Unpack &job)
{
  u64 end = IXS_AT(const IxsChunkRecord, job.records_address)->lane_offset[0];
  for (u64 index = 0; index < job.chunk_count * IXS_LANES; ++index) {
    const IxsLane lane = ixs_locate_lane(&job, index);
    if (lane.start != end || lane.start > lane.end || (index == 0 && end != 0))
      return IXS_ERR_OFFSET;
    end = lane.end;
  }
  return IXS_OK;
}

// Nearest level; ties keep the zero code first, then the lowest code.
u32 nearest_code(u32 zero_code, const double (&levels)[16], double target)
{
  u32 nearest = zero_code;
  for (u32 code = 0; code < 16; ++code)
    if (std::fabs(levels[code] - target) < std::fabs(levels[nearest] - target))
      nearest = code;
  return nearest;
}

bool has_slot(const IxsStreamState *state, u32 slot)
{
  return state != nullptr && state->arena.base_address != 0 &&
         state->arena.ring_depth <= IXS_MAX_RING_DEPTH && slot < state->arena.ring_depth;
}

} // namespace

u32 ixs_abi_version(void) { return IXS_ABI_VERSION; }

void ixs_struct_sizes(u32 sizes[7])
{
  const u32 all[] = {sizeof(IxsPayloadHeader), sizeof(IxsChunkRecord), sizeof(IxsCanonicalTables),
                     sizeof(IxsBf16Unpack), sizeof(IxsPacked4Unpack), sizeof(IxsSlabRingArena),
                     sizeof(IxsStreamState)};
  std::copy_n(all, 7, sizes);
}

void ixs_arena_counters(u64 *allocations, u64 *releases)
{
  *allocations = g_allocations;
  *releases = g_releases;
}

int32_t ixs_describe(const uint8_t *payload, u64 size, u64 payload_address,
                     IxsCanonicalTables *tables, IxsBf16Unpack *bf16, IxsPacked4Unpack *packed4)
{
  IxsPayloadHeader header;
  IXS_TRY(parse_header(payload, size, header));
  if (tables == nullptr || bf16 == nullptr || packed4 == nullptr)
    return IXS_ERR_ARGUMENT;
  *bf16 = {}, *packed4 = {};
  const u64 count = header.element_count, *at = header.sections;
  if (header.codec_id != IXS_LOSSLESS_BF16) {
    const u64 groups = ceil_div(count, IXS_GROUP_ELEMENTS);
    const uint16_t *scales = IXS_AT(const uint16_t, payload + at[0]);
    if (*std::max_element(scales, scales + groups) >= kFiniteLimit ||
        (count % 2 != 0 && payload[size - 1] >> 4 != 0))
      return IXS_ERR_VALUE;
    *packed4 = {count, groups, payload_address + at[0], payload_address + at[1], 0, 0, {}};
    for (u32 code = 0; code < 16; ++code)
      packed4->codebook_bits[code] = std::bit_cast<u32>(codebook_level(header.codec_id, code));
    return IXS_OK;
  }
  IXS_TRY(build_tables(payload + at[0], *tables));
  *bf16 = {count, ceil_div(count, IXS_CHUNK_ELEMENTS), header.aux, 8 * at[2],
           address_of(payload) + at[1], payload_address + at[2], payload_address + at[3], 0, 0, 0};
  IXS_TRY(check_lanes(*bf16));
  bf16->records_address = payload_address + at[1];
  // Bits after the last code, and the guard word, must be zero.
  const u64 words = ceil_div(header.aux, 32);
  const u32 *stream = IXS_AT(const u32, payload + at[2]);
  const u64 spare_mask = (u64{1} << (32 * words - header.aux)) - 1;
  if (words == 0 || stream[words] != 0 || (stream[words - 1] & spare_mask) != 0)
    return IXS_ERR_STREAM;
  return IXS_OK;
}

int32_t ixs_decode(const uint8_t *payload, u64 size, uint16_t *slab, u64 slab_elements)
{
  IxsCanonicalTables tables;
  IxsBf16Unpack bf16;
  IxsPacked4Unpack packed4;
  IXS_TRY(ixs_describe(payload, size, address_of(payload), &tables, &bf16, &packed4));
  const u64 count = bf16.element_count + packed4.element_count; // one of them is 0
  if (slab == nullptr || address_of(slab) % 2 != 0)
    return IXS_ERR_ARGUMENT;
  if (slab_elements < count)
    return IXS_ERR_CAPACITY;
  if (overlaps(payload, size, slab, 2 * count))
    return IXS_ERR_ALIAS;
  // Both codecs alternate between the store widths of the two kernel variants.
  bf16.slab_address = packed4.slab_address = address_of(slab);
  for (u64 lane = 0; lane < bf16.chunk_count * IXS_LANES; ++lane)
    if (ixs_decode_lane(&bf16, &tables, lane, lane % 2 == 0 ? 2 : 4) != 0)
      return IXS_ERR_STREAM;
  for (u64 first = 0; first < packed4.element_count; first += 8) {
    ixs_unpack_codes(&packed4, first / 2, 2);
    ixs_unpack_codes(&packed4, first / 2 + 1, 2);
    ixs_unpack_codes(&packed4, first / 4 + 1, 4);
  }
  return IXS_OK;
}

int32_t ixs_pack4(const uint16_t *bits, u64 count, u32 codec_id, uint8_t *payload,
                  u64 capacity, u64 *written)
{
  if (bits == nullptr || payload == nullptr || address_of(payload) % 8 != 0 ||
      written == nullptr || count == 0 || count > kMaxBytes ||
      (codec_id != IXS_PACKED_NF4 && codec_id != IXS_PACKED_INT4))
    return IXS_ERR_ARGUMENT;
  *written = 0;
  IxsPayloadHeader header = {IXS_MAGIC, IXS_FORMAT_VERSION, uint16_t(codec_id),
                             count, 0, IXS_GROUP_ELEMENTS, {}};
  fill_layout(header);
  if (capacity < header.total_bytes)
    return IXS_ERR_CAPACITY;
  if (overlaps(bits, 2 * count, payload, header.total_bytes))
    return IXS_ERR_ALIAS;
  const auto finite = [](u32 value) { return (value & 0x7FFF) < kFiniteLimit; };
  if (!std::all_of(bits, bits + count, finite))
    return IXS_ERR_VALUE;
  memset(payload, 0, header.total_bytes);
  memcpy(payload, &header, sizeof header);
  uint16_t *scales = IXS_AT(uint16_t, payload + header.sections[0]);
  uint8_t *codes = payload + header.sections[1];
  for (u64 first = 0; first < count; first += IXS_GROUP_ELEMENTS) {
    const u64 end = std::min<u64>(count, first + IXS_GROUP_ELEMENTS);
    u32 largest = 0;
    for (u64 i = first; i < end; ++i)
      largest = std::max(largest, bits[i] & 0x7FFFU);
    scales[first / IXS_GROUP_ELEMENTS] = uint16_t(largest);
    double levels[16];
    for (u32 code = 0; code < 16; ++code)
      levels[code] = double{codebook_level(codec_id, code)} * std::bit_cast<float>(largest << 16);
    for (u64 i = first; i < end; ++i) {
      const float target = std::bit_cast<float>(u32{bits[i]} << 16);
      const u32 code = nearest_code(codec_id == IXS_PACKED_NF4 ? 7 : 8, levels, target);
      codes[i / 2] = uint8_t(codes[i / 2] | (code << (4 * (i % 2))));
    }
  }
  *written = header.total_bytes;
  return IXS_OK;
}

int32_t ixs_arena_create(u64 slab_bytes, u32 ring_depth, IxsStreamState *state)
{
  if (state == nullptr || slab_bytes == 0 || slab_bytes > kMaxBytes ||
      ring_depth < IXS_MIN_RING_DEPTH || ring_depth > IXS_MAX_RING_DEPTH)
    return IXS_ERR_ARGUMENT;
  if (state->arena.base_address != 0)
    return IXS_ERR_TRANSITION;
  const u64 stride = ceil_div(slab_bytes, IXS_SLAB_ALIGNMENT) * IXS_SLAB_ALIGNMENT;
  void *base = std::aligned_alloc(IXS_SLAB_ALIGNMENT, stride * ring_depth);
  if (base == nullptr)
    return IXS_ERR_ALLOCATION;
  ++g_allocations;
  *state = {{address_of(base), slab_bytes, stride, ring_depth, IXS_SLAB_ALIGNMENT}, 0, {}};
  return IXS_OK;
}

int32_t ixs_arena_destroy(IxsStreamState *state)
{
  if (!has_slot(state, 0))
    return IXS_ERR_ARGUMENT;
  if (std::count(state->slot_state, state->slot_state + IXS_MAX_RING_DEPTH, IXS_SLOT_IN_USE) != 0)
    return IXS_ERR_TRANSITION;
  std::free(IXS_AT(void, state->arena.base_address));
  *state = {};
  ++g_releases;
  return IXS_OK;
}

int32_t ixs_ring_acquire(IxsStreamState *state, u32 *slot, u64 *slab_address)
{
  if (!has_slot(state, 0) || slot == nullptr || slab_address == nullptr)
    return IXS_ERR_ARGUMENT;
  const auto next = u32(state->acquired % state->arena.ring_depth);
  if (state->slot_state[next] != IXS_SLOT_FREE)
    return IXS_ERR_TRANSITION;
  state->slot_state[next] = IXS_SLOT_TRANSFERRING;
  ++state->acquired;
  *slot = next;
  *slab_address = state->arena.base_address + next * state->arena.slab_stride;
  return IXS_OK;
}

int32_t ixs_ring_transition(IxsStreamState *state, u32 slot, u32 next)
{
  if (!has_slot(state, slot))
    return IXS_ERR_ARGUMENT;
  const u32 current = state->slot_state[slot];
  const bool may_advance = current == IXS_SLOT_TRANSFERRING || current == IXS_SLOT_READY;
  const bool may_free = current != IXS_SLOT_FREE && current != IXS_SLOT_READY;
  if (!(may_advance && next == current + 1) && !(may_free && next == IXS_SLOT_FREE))
    return IXS_ERR_TRANSITION;
  state->slot_state[slot] = next;
  return IXS_OK;
}

int32_t ixs_ring_decode(IxsStreamState *state, u32 slot, const uint8_t *payload, u64 size)
{
  if (!has_slot(state, slot))
    return IXS_ERR_ARGUMENT;
  if (state->slot_state[slot] != IXS_SLOT_DECODING)
    return IXS_ERR_TRANSITION;
  const IxsSlabRingArena &arena = state->arena;
  uint16_t *slab = IXS_AT(uint16_t, arena.base_address + slot * arena.slab_stride);
  IXS_TRY(ixs_decode(payload, size, slab, arena.slab_bytes / 2));
  state->slot_state[slot] = IXS_SLOT_READY;
  return IXS_OK;
}
