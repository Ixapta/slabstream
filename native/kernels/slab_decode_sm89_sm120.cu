// Slab decode kernels for sm_89 and sm_120, which store four BF16 values at a time.
// slab_decode_sm86.cu states the launch contract.
#include "ixapta_slabstream.h"

constexpr uint32_t kStoreWidth = 4;

extern "C" __global__ void ixs_sm89_sm120_bf16_unpack(const IxsBf16Unpack *__restrict__ job)
{
  ixs_run_lane(job, kStoreWidth);
}

extern "C" __global__ void ixs_sm89_sm120_packed4_unpack(const IxsPacked4Unpack *__restrict__ job)
{
  ixs_unpack_codes(job, uint64_t{blockIdx.x} * blockDim.x + threadIdx.x, kStoreWidth);
}
