// Slab decode kernels for sm_86, which store two BF16 values at a time.
//
// Launch contract: blockDim.x is a multiple of 32, and blockDim.x * gridDim.x covers 32
// lanes per chunk, or element_count / kStoreWidth rounded up. The descriptor is in device
// memory, so the argument stays constant under CUDA Graph capture, and comes from
// ixs_describe, which validates the payload. Payloads and slabs are 256-byte aligned.
#include "ixapta_slabstream.h"

constexpr uint32_t kStoreWidth = 2;

extern "C" __global__ void ixs_sm86_bf16_unpack(const IxsBf16Unpack *__restrict__ job)
{
  ixs_run_lane(job, kStoreWidth);
}

extern "C" __global__ void ixs_sm86_packed4_unpack(const IxsPacked4Unpack *__restrict__ job)
{
  ixs_unpack_codes(job, uint64_t{blockIdx.x} * blockDim.x + threadIdx.x, kStoreWidth);
}
