// Self-test of the host reference, run under sanitizers. Payloads sit in exactly sized
// heap buffers, so any access past an end is reported.
#include <algorithm>
#include <cstdio>
#include <vector>

#include "ixapta_slabstream.h"

namespace {

using u64 = uint64_t;
using Bytes = std::vector<uint8_t>;
using Bits = std::vector<uint16_t>;

int g_checks = 0, g_failures = 0;

void check(bool passed, const char *what)
{
  ++g_checks;
  if (!passed) {
    ++g_failures;
    std::printf("FAILED %s (check %d)\n", what, g_checks);
  }
}

Bits elements(u64 count)
{
  Bits bits(count);
  for (u64 i = 0; i < count; ++i)
    bits[i] = uint16_t((i * 2654435761U >> 7) & 0x83FF);
  return bits;
}

// Exponents 0..7 get the eight 3-bit codes, which cross stream words.
Bytes encode_lossless(const Bits &bits)
{
  const u64 count = bits.size(), used = 3 * count, chunks = (count + 4095) / 4096;
  const u64 stream = 320 + 72 * chunks, verbatim = stream + 4 * ((used + 31) / 32 + 1);
  const IxsPayloadHeader header = {IXS_MAGIC, 1, IXS_LOSSLESS_BF16, count, verbatim + count, used,
                                   {64, 320, stream, verbatim}};
  Bytes payload(header.total_bytes);
  memcpy(payload.data(), &header, sizeof header);
  std::fill_n(&payload[64], 8, uint8_t{3});
  for (u64 chunk = 0; chunk < chunks; ++chunk) {
    const u64 origin = 3 * 4096 * chunk;
    IxsChunkRecord record = {8 * stream + origin, {}};
    for (u64 lane = 0; lane < IXS_LANES; ++lane)
      record.lane_offset[lane] = uint16_t(std::min(384 * lane, used - origin));
    memcpy(&payload[320 + 72 * chunk], &record, sizeof record);
  }
  for (u64 at = 0; at < used; ++at) // words are little-endian, bits MSB first
    if (bits[at / 3] >> (9 - at % 3) & 1)
      payload[stream + (at / 8 ^ 3)] |= uint8_t(0x80 >> at % 8);
  for (u64 i = 0; i < count; ++i)
    payload[verbatim + i] = uint8_t((bits[i] >> 8 & 0x80) | (bits[i] & 0x7F));
  return payload;
}

Bytes encode_packed(const Bits &bits)
{
  Bytes payload(64 + 2 * ((bits.size() + 63) / 64) + (bits.size() + 1) / 2);
  u64 size = 0;
  ixs_pack4(bits.data(), bits.size(), IXS_PACKED_NF4, payload.data(), payload.size(), &size);
  check(size == payload.size(), "pack");
  return payload;
}

int32_t decode(const Bytes &payload, Bits &slab)
{
  return ixs_decode(payload.data(), payload.size(), slab.data(), slab.size());
}

void test_damage(const Bytes &payload, u64 count)
{
  Bits slab(count), small(count - 1);
  check(decode(payload, small) == IXS_ERR_CAPACITY, "small slab");
  for (u64 size = 1; size < payload.size(); ++size)
    check(decode(Bytes(payload.data(), payload.data() + size), slab) != IXS_OK, "truncated");
  // Damage past the header may still decode; the sanitizers watch every access.
  for (u64 at = 0; at < payload.size(); ++at)
    for (const int mask : {0x01, 0x80, 0xFF}) {
      Bytes damaged = payload;
      damaged[at] = uint8_t(damaged[at] ^ mask);
      check(decode(damaged, slab) != IXS_OK || at >= 64, "damaged header");
    }
}

void test_ring(uint32_t depth)
{
  const Bits bits = elements(200);
  const Bytes payload = encode_lossless(bits);
  IxsStreamState state = {};
  check(ixs_arena_create(400, depth, &state) == IXS_OK, "create");
  check(ixs_arena_create(400, depth, &state) == IXS_ERR_TRANSITION, "second create");
  uint32_t slot = 0;
  u64 address = 0;
  const auto step = [&](uint32_t next) { return ixs_ring_transition(&state, slot, next); };
  const auto load = [&](u64 size) { return ixs_ring_decode(&state, slot, payload.data(), size); };
  for (uint32_t i = 0; i < 3 * depth; ++i) {
    check(ixs_ring_acquire(&state, &slot, &address) == IXS_OK && slot == i % depth, "wrap");
    check(step(IXS_SLOT_DECODING) == IXS_OK && load(99) != IXS_OK, "bad load");
    check(load(payload.size()) == IXS_OK && step(IXS_SLOT_IN_USE) == IXS_OK, "load");
    check(address == state.arena.base_address + slot * 512 &&
              memcmp(IXS_AT(void, address), bits.data(), 400) == 0, "slab");
    check(load(payload.size()) == IXS_ERR_TRANSITION, "overwrite in use");
    check(ixs_arena_destroy(&state) == IXS_ERR_TRANSITION, "destroy in use");
    check(step(IXS_SLOT_FREE) == IXS_OK, "release");
  }
  check(ixs_arena_destroy(&state) == IXS_OK, "destroy");
  check(ixs_arena_destroy(&state) != IXS_OK, "second destroy");
}

} // namespace

int main()
{
  for (const u64 count : {1, 127, 129, 4096, 4097, 9000}) {
    const Bits bits = elements(count);
    Bits slab(count);
    check(decode(encode_lossless(bits), slab) == IXS_OK && slab == bits, "lossless");
    check(decode(encode_packed(bits), slab) == IXS_OK, "packed");
  }
  test_damage(encode_lossless(elements(131)), 131);
  test_damage(encode_packed(elements(131)), 131);
  for (const uint32_t depth : {2, 3, 4})
    test_ring(depth);
  u64 allocations = 0, releases = 0;
  ixs_arena_counters(&allocations, &releases);
  check(allocations == 3 && releases == 3, "arena counters");
  std::printf("checks=%d failures=%d ", g_checks, g_failures);
  std::printf("arena_allocations=%lu arena_releases=%lu\n", allocations, releases);
  return g_failures == 0 ? 0 : 1;
}
