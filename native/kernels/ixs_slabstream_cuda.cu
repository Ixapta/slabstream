// v5 static-slab ring engine. Streaming calls neither allocate nor block the host.
#define IXS_V5_HOST_IMPLEMENTATION
#include "ixapta_slabstream_v5.h"

#include <cuda_runtime.h>

// Each warp decodes one chunk.
extern "C" __global__ void __launch_bounds__(256, 4) ixs_v3_bf16_unpack_kernel(IxsV3DecodeJob job) {
	__shared__ IxsV3Tables tables;
	for (u32 i = threadIdx.x; i < sizeof tables / 4; i += blockDim.x)
		((u32 *)&tables)[i] = IXS_AT(u32, job.tables_address)[i];
	__syncthreads();
	u64 index = u64{blockIdx.x} * blockDim.x + threadIdx.x;
	if (index / kLanes < job.chunk_count && ixs_v3_decode_lane(&job, &tables, index))
		*IXS_AT(volatile u32, job.fault_address) = 1;
}

// For race checks.
extern "C" __global__ void ixs_poison_nan_kernel(u16 *slab, u64 count) {
	for (u64 i = u64{blockIdx.x} * blockDim.x + threadIdx.x; i < count;
			 i += u64{gridDim.x} * blockDim.x)
		slab[i] = 0x7FC1u;
}

extern "C" __global__ void ixs_spin_cycles_kernel(u64 cycles) {
	u64 start = clock64();
	while (clock64() - start < cycles);
}

struct IxsCudaStats {
	u64 uploads, decodes;
	u32 fault; // damaged stream
	i32 last_cuda_error;
};

enum { ready_ev, done_ev, h2d_done_ev, stg_free_ev };

struct Engine {
	u8 *slabs, *staging;
	u64 slot_bytes, staging_bytes;
	u32 depth, staging_count;
	void *owned;
	u32 *fault; // pinned
	cudaStream_t dma_stream, decode_stream;
	cudaEvent_t ring[kMaxRingDepth][4];
	IxsV3DecodeJob staged[kMaxRingDepth];
	IxsCudaStats stats;
};

#define NEED(condition) if (!(condition)) return IXS_ARGUMENT
#define TRY(call) if (i32 status = (call)) return status
#define CU(call) TRY(ixs_cuda(e, call))

static i32 ixs_cuda(Engine *e, cudaError_t error) {
	return error ? e->stats.last_cuda_error = error, IXS_CUDA : IXS_OK;
}

static i32 ixs_open(Engine *e) {
	int low, high;
	CU(cudaDeviceGetStreamPriorityRange(&low, &high));
	CU(cudaStreamCreateWithPriority(&e->dma_stream, cudaStreamNonBlocking, high));
	CU(cudaStreamCreateWithPriority(&e->decode_stream, cudaStreamNonBlocking, low));
	CU(cudaMallocHost(&e->fault, sizeof *e->fault));
	*e->fault = 0;
	for (auto &slot : e->ring)
		for (auto &event : slot) CU(cudaEventCreateWithFlags(&event, cudaEventDisableTiming));
	return IXS_OK;
}

// Order stream after earlier writes and uses of the slot.
static i32 ixs_reclaim(Engine *e, u32 slot, cudaStream_t stream) {
	for (u32 event : {ready_ev, done_ev}) CU(cudaStreamWaitEvent(stream, e->ring[slot][event]));
	return IXS_OK;
}

static i32 ixs_upload(Engine *e, void *target, const void *pinned, u64 bytes, cudaEvent_t written) {
	CU(cudaMemcpyAsync(target, pinned, bytes, cudaMemcpyHostToDevice, e->dma_stream));
	++e->stats.uploads;
	return ixs_cuda(e, cudaEventRecord(written, e->dma_stream));
}

// Engines are single-threaded. Bases and sizes are multiples of 256.
extern "C" {
void ixs_cuda_engine_destroy(Engine *e) {
	for (cudaStream_t stream : {e->dma_stream, e->decode_stream})
		if (stream) {
			cudaStreamSynchronize(stream);
			cudaStreamDestroy(stream);
		}
	for (auto &slot : e->ring)
		for (cudaEvent_t event : slot) if (event) cudaEventDestroy(event);
	if (e->fault) cudaFreeHost(e->fault);
	cudaFree(e->owned);
	delete e;
}

i32 ixs_cuda_engine_attach(void *slabs, u64 slot_bytes, u32 depth, void *staging,
		u64 staging_bytes, u32 staging_count, Engine **out) {
	NEED(out && slabs && slot_bytes && depth && depth <= kMaxRingDepth);
	NEED(staging_count <= kMaxRingDepth && (!staging_count || (staging && staging_bytes)));
	NEED((uintptr_t(slabs) | slot_bytes | uintptr_t(staging) | staging_bytes) % 256 == 0);
	auto *e = new (std::nothrow) Engine{
			(u8 *)slabs, (u8 *)staging, slot_bytes, staging_bytes, depth, staging_count};
	if (!e) return IXS_RESOURCE;
	if (i32 status = ixs_open(e)) return ixs_cuda_engine_destroy(e), status;
	*out = e;
	return IXS_OK;
}

i32 ixs_cuda_engine_create_owned(u64 slot_bytes, u32 depth, u64 staging_bytes,
		u32 staging_count, Engine **out) {
	NEED(depth <= kMaxRingDepth && staging_count <= kMaxRingDepth);
	NEED((slot_bytes | staging_bytes) >> 48 == 0);
	u8 *base;
	if (cudaMalloc(&base, slot_bytes * depth + staging_bytes * staging_count)) return IXS_CUDA;
	if (i32 status = ixs_cuda_engine_attach(base, slot_bytes, depth,
					base + slot_bytes * depth, staging_bytes, staging_count, out))
		return cudaFree(base), status;
	(*out)->owned = base;
	return IXS_OK;
}

void *ixs_cuda_engine_slot_ptr(const Engine *e, u32 slot) {
	return e && slot < e->depth ? e->slabs + slot * e->slot_bytes : nullptr;
}

// Pinned sources must stay unchanged until the slot is ready.
i32 ixs_cuda_async_h2d_raw(Engine *e, u32 slot, const void *pinned, u64 bytes) {
	void *slab = ixs_cuda_engine_slot_ptr(e, slot);
	NEED(slab && pinned && bytes <= e->slot_bytes);
	TRY(ixs_reclaim(e, slot, e->dma_stream));
	return ixs_upload(e, slab, pinned, bytes, e->ring[slot][ready_ev]);
}

i32 ixs_cuda_async_h2d_staging(Engine *e, u32 staging, const void *pinned, u64 bytes) {
	NEED(e && staging < e->staging_count && bytes <= e->staging_bytes);
	u8 *target = e->staging + staging * e->staging_bytes;
	IxsV3DecodeJob job;
	e->staged[staging] = {};
	TRY(ixs_v3_describe(IXS_AT(u8, pinned), bytes, uintptr_t(target), &job));
	CU(cudaStreamWaitEvent(e->dma_stream, e->ring[staging][stg_free_ev]));
	TRY(ixs_upload(e, target, pinned, bytes, e->ring[staging][h2d_done_ev]));
	e->staged[staging] = job;
	return IXS_OK;
}

// The payload is in device memory.
i32 ixs_cuda_launch_v3_decode_dev(Engine *e, u32 slot, const IxsV3DecodeJob *source) {
	void *slab = ixs_cuda_engine_slot_ptr(e, slot);
	NEED(slab && source && source->chunk_count && source->element_count <= e->slot_bytes / 2);
	TRY(ixs_reclaim(e, slot, e->decode_stream));
	IxsV3DecodeJob job = *source;
	job.slab_address = uintptr_t(slab);
	job.fault_address = uintptr_t(e->fault);
	ixs_v3_bf16_unpack_kernel<<<u32((job.chunk_count + 7) / 8), 256, 0, e->decode_stream>>>(job);
	CU(cudaGetLastError());
	++e->stats.decodes;
	return ixs_cuda(e, cudaEventRecord(e->ring[slot][ready_ev], e->decode_stream));
}

i32 ixs_cuda_decode_from_staging_v3(Engine *e, u32 slot, u32 staging) {
	NEED(e && staging < e->staging_count);
	CU(cudaStreamWaitEvent(e->decode_stream, e->ring[staging][h2d_done_ev]));
	TRY(ixs_cuda_launch_v3_decode_dev(e, slot, &e->staged[staging]));
	return ixs_cuda(e, cudaEventRecord(e->ring[staging][stg_free_ev], e->decode_stream));
}

i32 ixs_cuda_async_h2d_and_decode_v3(
		Engine *e, u32 slot, u32 staging, const void *pinned, u64 bytes) {
	TRY(ixs_cuda_async_h2d_staging(e, staging, pinned, bytes));
	return ixs_cuda_decode_from_staging_v3(e, slot, staging);
}

i32 ixs_cuda_wait_ready(Engine *e, u32 slot, cudaStream_t stream) {
	NEED(e && slot < e->depth);
	return ixs_cuda(e, cudaStreamWaitEvent(stream, e->ring[slot][ready_ev]));
}

i32 ixs_cuda_release_slot(Engine *e, u32 slot, cudaStream_t stream) {
	NEED(e && slot < e->depth);
	return ixs_cuda(e, cudaEventRecord(e->ring[slot][done_ev], stream));
}

i32 ixs_cuda_poison_slot_nan(Engine *e, u32 slot) {
	auto *slab = (u16 *)ixs_cuda_engine_slot_ptr(e, slot);
	NEED(slab);
	TRY(ixs_reclaim(e, slot, e->decode_stream));
	ixs_poison_nan_kernel<<<1024, 256, 0, e->decode_stream>>>(slab, e->slot_bytes / 2);
	CU(cudaGetLastError());
	return ixs_cuda_release_slot(e, slot, e->decode_stream);
}

// Role 1 is the DMA stream, 2 the decode stream.
i32 ixs_cuda_inject_spin(Engine *e, u32 role, u64 cycles) {
	NEED(e && (role == 1 || role == 2));
	ixs_spin_cycles_kernel<<<1, 1, 0, role == 1 ? e->dma_stream : e->decode_stream>>>(cycles);
	return ixs_cuda(e, cudaGetLastError());
}

i32 ixs_cuda_get_stats(const Engine *e, IxsCudaStats *stats) {
	NEED(e && stats);
	*stats = e->stats;
	stats->fault = *IXS_AT(volatile u32, e->fault);
	return IXS_OK;
}
}
