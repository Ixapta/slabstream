/* Native slab engine ABI, shared by the host reference, the CUDA kernels and the
 * ctypes bridge. Addresses are uint64_t, so they can name host or device memory.
 * slab_oracle.py documents the payload layout. */
#ifndef IXAPTA_SLABSTREAM_H
#define IXAPTA_SLABSTREAM_H

#include <assert.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#ifdef __CUDACC__
#define IXS_INLINE static __forceinline__ __host__ __device__
#else
#define IXS_INLINE static inline
#endif
#define IXS_AT(type, address) ((type *)(uintptr_t)(address))

enum {
  IXS_ABI_VERSION = 1, IXS_FORMAT_VERSION = 1, IXS_MAGIC = 0x42535849, /* "IXSB" */
  IXS_LANES = 32, IXS_LANE_ELEMENTS = 128, IXS_CHUNK_ELEMENTS = 4096, IXS_GROUP_ELEMENTS = 64,
  IXS_SLAB_ALIGNMENT = 256, IXS_MIN_RING_DEPTH = 2, IXS_MAX_RING_DEPTH = 4
};

enum { IXS_LOSSLESS_BF16 = 0, IXS_PACKED_NF4 = 1, IXS_PACKED_INT4 = 2 };

/* Returned by every function with an int32_t result. */
enum {
  IXS_OK,
  IXS_ERR_ARGUMENT, /* null or misaligned pointer, or value out of range */
  IXS_ERR_SIZE, IXS_ERR_HEADER, IXS_ERR_CODE_TABLE, IXS_ERR_OFFSET,
  IXS_ERR_STREAM, /* invalid code, lane overrun or nonzero padding */
  IXS_ERR_VALUE,  /* non-finite value or nonzero spare nibble */
  IXS_ERR_CAPACITY, IXS_ERR_ALIAS, IXS_ERR_ALLOCATION, IXS_ERR_TRANSITION
};

/* Slot life cycle 0..4, in order; IN_USE is followed by FREE. */
enum {
  IXS_SLOT_FREE, IXS_SLOT_TRANSFERRING, IXS_SLOT_DECODING, IXS_SLOT_READY, IXS_SLOT_IN_USE
};

typedef struct {
  uint32_t magic;
  uint16_t version, codec_id;
  uint64_t element_count, total_bytes;
  uint64_t aux; /* lossless: stream bits; packed: group size */
  uint64_t sections[4];
} IxsPayloadHeader;

typedef struct {
  uint64_t bit_offset; /* counted from payload bit 0 */
  uint16_t lane_offset[IXS_LANES];
} IxsChunkRecord;

/* Indexed by code length 0..16. A left-aligned 16-bit window below limit[l] starts
 * with a code of at most l bits. */
typedef struct {
  uint32_t first_code[17], symbol_offset[17], limit[17];
  uint8_t symbols[256];
} IxsCanonicalTables;

/* status_address names a uint32_t that a kernel ORs with 1 << IXS_ERR_*. */
typedef struct {
  uint64_t element_count, chunk_count, stream_bits;
  uint64_t stream_bit_base; /* payload bit at which the stream starts */
  uint64_t records_address, stream_address, verbatim_address, tables_address;
  uint64_t slab_address, status_address;
} IxsBf16Unpack;

typedef struct {
  uint64_t element_count, group_count, scales_address, codes_address;
  uint64_t slab_address, status_address;
  uint32_t codebook_bits[16]; /* FP32 bit patterns */
} IxsPacked4Unpack;

typedef struct {
  uint64_t base_address, slab_bytes;
  uint64_t slab_stride; /* slab_bytes rounded up to slab_alignment */
  uint32_t ring_depth, slab_alignment;
} IxsSlabRingArena;

/* Used by one thread. Slot k stays at base_address + k * slab_stride. */
typedef struct {
  IxsSlabRingArena arena;
  uint64_t acquired; /* slots handed out; the next is acquired % depth */
  uint32_t slot_state[IXS_MAX_RING_DEPTH];
} IxsStreamState;

/* No struct has padding, so size and last offset pin every field. */
#define IXS_LAYOUT(type, size, last, offset) \
  static_assert(sizeof(type) == (size) && offsetof(type, last) == (offset), #type " changed")
IXS_LAYOUT(IxsPayloadHeader, 64, sections, 32);
IXS_LAYOUT(IxsChunkRecord, 72, lane_offset, 8);
IXS_LAYOUT(IxsCanonicalTables, 460, symbols, 204);
IXS_LAYOUT(IxsBf16Unpack, 80, status_address, 72);
IXS_LAYOUT(IxsPacked4Unpack, 112, codebook_bits, 48);
IXS_LAYOUT(IxsSlabRingArena, 32, slab_alignment, 28);
IXS_LAYOUT(IxsStreamState, 56, slot_state, 40);

/* The kernels and the host reference share the decoders below. width, 2 or 4, is the
 * number of elements that one store writes. */

/* Elements and stream bits of one lane, numbered across the whole slab. */
typedef struct {
  uint64_t first, start, end;
  uint32_t count;
} IxsLane;

IXS_INLINE IxsLane ixs_locate_lane(const IxsBf16Unpack *job, uint64_t lane)
{
  const uint64_t chunk = lane / IXS_LANES, index = lane % IXS_LANES;
  const IxsChunkRecord *record = IXS_AT(const IxsChunkRecord, job->records_address) + chunk;
  IxsLane found = {lane * IXS_LANE_ELEMENTS, 0, job->stream_bits, 0};
  if (chunk >= job->chunk_count)
    return found;
  if (found.first < job->element_count) {
    const uint64_t left = job->element_count - found.first;
    found.count = left < IXS_LANE_ELEMENTS ? (uint32_t)left : (uint32_t)IXS_LANE_ELEMENTS;
  }
  const uint64_t base = record->bit_offset - job->stream_bit_base;
  found.start = base + record->lane_offset[index];
  if (index + 1 < IXS_LANES)
    found.end = base + record->lane_offset[index + 1];
  else if (chunk + 1 < job->chunk_count)
    found.end = record[1].bit_offset - job->stream_bit_base;
  return found;
}

/* Length of the code that starts a 16-bit window, or 17 if there is none. */
IXS_INLINE uint32_t ixs_code_length(const IxsCanonicalTables *tables, uint32_t window)
{
  uint32_t shorter = 0;
  for (uint32_t step = 8; step != 0; step /= 2)
    shorter += window >= tables->limit[shorter + step] ? step : 0u;
  return window >= tables->limit[16] ? 17u : shorter + 1u;
}

IXS_INLINE void ixs_store(uint16_t *slab, uint64_t values, uint32_t count)
{
#ifdef __CUDACC__
  if (count == 4)
    *(uint64_t *)slab = values;
  else if (count == 2)
    *(uint32_t *)slab = (uint32_t)values;
  else
#endif
    for (uint32_t k = 0; k < count; ++k)
      slab[k] = (uint16_t)(values >> (16 * k));
}

/* Decode one lane. Returns 0, or 1 << IXS_ERR_STREAM. */
IXS_INLINE uint32_t ixs_decode_lane(const IxsBf16Unpack *job, const IxsCanonicalTables *tables,
                                    uint64_t index, uint32_t width)
{
  const IxsLane lane = ixs_locate_lane(job, index);
  const uint32_t *stream = IXS_AT(const uint32_t, job->stream_address);
  const uint8_t *verbatim = IXS_AT(const uint8_t, job->verbatim_address) + lane.first;
  uint16_t *slab = IXS_AT(uint16_t, job->slab_address) + lane.first;
  uint64_t position = lane.start, values = 0;
  if (lane.count == 0)
    return 0;
  for (uint32_t i = 0; i < lane.count; ++i) {
    if (position >= lane.end)
      return 1u << IXS_ERR_STREAM;
    /* position < stream_bits, so the second word is at most the zero guard. */
    const uint32_t *word = stream + (position >> 5);
    const uint64_t pair = ((uint64_t)word[0] << 32) | word[1];
    const uint32_t window = (uint32_t)(pair >> (48 - (position & 31))) & 0xFFFFu;
    const uint32_t length = ixs_code_length(tables, window), slot = i % width;
    if (length > 16)
      return 1u << IXS_ERR_STREAM;
    const uint32_t rank = (window >> (16 - length)) - tables->first_code[length];
    const uint32_t exponent = tables->symbols[(rank + tables->symbol_offset[length]) & 0xFFu];
    const uint32_t rest = verbatim[i]; /* (sign << 7) | mantissa */
    values |= (uint64_t)(((rest & 0x80u) << 8) | (exponent << 7) | (rest & 0x7Fu)) << (16 * slot);
    position += length;
    if (slot + 1 == width || i + 1 == lane.count) {
      ixs_store(slab + i - slot, values, slot + 1);
      values = 0;
    }
  }
  return position == lane.end ? 0 : 1u << IXS_ERR_STREAM;
}

/* Dequantize elements [width * index, width * index + width): one FP32 product each,
 * rounded to BF16, nearest even. */
IXS_INLINE void ixs_unpack_codes(const IxsPacked4Unpack *job, uint64_t index, uint32_t width)
{
  const uint64_t first = width * index;
  uint64_t values = 0;
  uint32_t count = 0;
  for (; count < width && first + count < job->element_count; ++count) {
    const uint64_t at = first + count;
    const uint32_t codes = IXS_AT(const uint8_t, job->codes_address)[at / 2];
    const uint32_t scale_bits =
        (uint32_t)IXS_AT(const uint16_t, job->scales_address)[at / IXS_GROUP_ELEMENTS] << 16;
    float level, scale;
    memcpy(&level, &job->codebook_bits[(codes >> (4 * (at % 2))) & 15], 4);
    memcpy(&scale, &scale_bits, 4);
    level *= scale;
    uint32_t raw;
    memcpy(&raw, &level, 4);
    values |= (uint64_t)((raw + 0x7FFFu + ((raw >> 16) & 1u)) >> 16) << (16 * count);
  }
  ixs_store(IXS_AT(uint16_t, job->slab_address) + first, values, count);
}

#ifdef __CUDACC__
/* Body of both lossless kernels. Lane i of a warp decodes elements
 * [128 * i, 128 * i + 127] of one chunk. */
static __forceinline__ __device__ void ixs_run_lane(const IxsBf16Unpack *job, uint32_t width)
{
  __shared__ IxsCanonicalTables tables;
  for (uint32_t i = threadIdx.x; i < sizeof tables / 4; i += blockDim.x)
    reinterpret_cast<uint32_t *>(&tables)[i] = IXS_AT(const uint32_t, job->tables_address)[i];
  __syncthreads();
  const uint64_t lane = uint64_t{blockIdx.x} * blockDim.x + threadIdx.x;
  if (const uint32_t fault = ixs_decode_lane(job, &tables, lane, width))
    atomicOr(IXS_AT(uint32_t, job->status_address), fault);
}
#else
#ifdef __cplusplus
extern "C" {
#endif
/* Payloads must be 8-byte aligned. */
uint32_t ixs_abi_version(void);
void ixs_struct_sizes(uint32_t sizes[7]); /* in declaration order */
/* Totals of the whole process. */
void ixs_arena_counters(uint64_t *allocations, uint64_t *releases);

/* Validate a payload and describe it as if stored at payload_address. Only the job of
 * its codec is filled; the caller sets tables_address, slab_address and status_address. */
int32_t ixs_describe(const uint8_t *payload, uint64_t size, uint64_t payload_address,
                     IxsCanonicalTables *tables, IxsBf16Unpack *bf16, IxsPacked4Unpack *packed4);
/* Decode any codec. Even on error, only slab[0 .. element_count) may be written. */
int32_t ixs_decode(const uint8_t *payload, uint64_t size, uint16_t *slab, uint64_t slab_elements);
/* Quantize finite BF16 values into a complete packed payload. */
int32_t ixs_pack4(const uint16_t *bits, uint64_t count, uint32_t codec_id, uint8_t *payload,
                  uint64_t capacity, uint64_t *written);

/* state must be zero-initialized. Creation is the engine's only allocation. */
int32_t ixs_arena_create(uint64_t slab_bytes, uint32_t ring_depth, IxsStreamState *state);
/* Fails with IXS_ERR_TRANSITION while any slot is IN_USE. */
int32_t ixs_arena_destroy(IxsStreamState *state);
/* Move the next slot in ring order from FREE to TRANSFERRING. */
int32_t ixs_ring_acquire(IxsStreamState *state, uint32_t *slot, uint64_t *slab_address);
/* Take one life-cycle step, or abandon a load. Only ixs_ring_decode makes a slot READY. */
int32_t ixs_ring_transition(IxsStreamState *state, uint32_t slot, uint32_t next);
/* Decode into a DECODING slot. It becomes READY, or stays DECODING on error. */
int32_t ixs_ring_decode(IxsStreamState *state, uint32_t slot, const uint8_t *payload,
                        uint64_t size);
#ifdef __cplusplus
}
#endif
#endif
#endif
