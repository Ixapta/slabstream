/* v5 ABI: IXSB v3 lossless BF16 payloads and the host staging worker.
 * Payload: header, tables, chunk infos, verbatim bytes (sign << 7 | mantissa), Huffman-coded
 * exponents, guard words. Lane l of a chunk codes elements 256 * group + 8 * l + k from the
 * highest bit down; its word w is at 32 * (row_offset + w) + l. */
#pragma once
#include <cstdint>

using u8 = uint8_t;
using u16 = uint16_t;
using u32 = uint32_t;
using u64 = uint64_t;
using i32 = int32_t;

#ifdef __CUDACC__
#define IXS_INLINE static __forceinline__ __host__ __device__
#else
#define IXS_INLINE static inline
#endif
#define IXS_AT(type, address) ((type *)(uintptr_t)(address))

enum {
	kIxsV5AbiVersion = 5, kIxsV3Version = 3, kIxsV3Magic = 0x33565849, /* "IXV3" */
	kLanes = 32, kVecWidth = 8, kChunkElements = 4096, kFastLutBits = 11, kFastLutSize = 2048,
	kMaxCodeBits = 16, kGuardWords = 8, kMaxRingDepth = 8
};

enum {
	IXS_OK, IXS_ARGUMENT, IXS_SIZE, IXS_MAGIC, IXS_OFFSET, IXS_STREAM, IXS_CAPACITY, IXS_RESOURCE,
	IXS_CUDA
};

struct alignas(16) IxsV3Header {
	u32 magic, version;
	u64 element_count, total_bytes, chunk_count;
	u64 tables_offset, chunk_offset, verbatim_offset, stream_offset;
};

/* fast_lut2 maps 11 bits to symbols (8 bits each) | first length << 16 | total length << 20 |
 * symbol count << 24, or to 0 if the first code is longer. */
struct alignas(16) IxsV3Tables {
	u32 fast_lut2[kFastLutSize], first_code[17], symbol_offset[17], limit[17];
	u8 symbols[256];
	u32 reserved;
};

struct alignas(8) IxsV3ChunkInfo {
	u32 row_offset; /* in rows of 32 words */
	u16 lane_words, element_count;
};

struct IxsV3DecodeJob {
	u64 element_count, chunk_count;
	u64 tables_address, chunk_address, verbatim_address, stream_address, slab_address;
	u64 fault_address; /* a u32, set to 1 on damage */
};

static_assert(sizeof(IxsV3Header) == 64 && sizeof(IxsV3Tables) == 8656 &&
							sizeof(IxsV3ChunkInfo) == 8 && sizeof(IxsV3DecodeJob) == 64);

/* Join the low two exponents and verbatim bytes into two BF16 values. */
IXS_INLINE u32 ixs_v3_join2(u64 e, u64 v) {
	e = (e & 0xFF) | (e & 0xFF00u) << 8;
	v = (v & 0xFF) | (v & 0xFF00u) << 8;
	return u32((v & 0x800080u) << 8 | e << 7 | (v & 0x7F007Fu));
}

/* Decode lane index % 32 of chunk index / 32, on the host or in a kernel. Nonzero is damage. */
IXS_INLINE u32 ixs_v3_decode_lane(const IxsV3DecodeJob *job, const IxsV3Tables *tables, u64 index) {
	IxsV3ChunkInfo info = IXS_AT(IxsV3ChunkInfo, job->chunk_address)[index / kLanes];
	u64 lane = index % kLanes, first = index / kLanes * kChunkElements;
	u64 end = first + info.element_count;
	const u32 *words = IXS_AT(u32, job->stream_address) + u64{info.row_offset} * kLanes + lane;
	u16 *slab = IXS_AT(u16, job->slab_address);
	u64 bits = 0; /* unread, left-aligned */
	u32 next = 0, held = 0, fault = 0;
	for (u64 at = first + lane * kVecWidth; at < end; at += kLanes * kVecWidth) {
		u32 count = end - at < 8 ? u32(end - at) : 8;
		u64 exp_pack = 0;
		for (u32 done = 0; done < count;) {
			if (held <= 32) {
				u64 word = next < info.lane_words ? words[next * kLanes] : 0u;
				bits |= word << (32 - held);
				held += 32, ++next;
			}
			u32 entry = tables->fast_lut2[bits >> (64 - kFastLutBits)];
			u32 pair = entry >> 24 == 2 && done + 2 <= count;
			u32 symbols = entry & (pair ? 0xFFFF : 0xFF), length = entry >> (pair ? 20 : 16) & 15u;
			if (length == 0) {
				u32 window = u32(bits >> 48);
				length = kFastLutBits + 1;
				while (length < kMaxCodeBits && window >= tables->limit[length]) ++length;
				fault |= window >= tables->limit[length];
				symbols = tables->symbols[(tables->symbol_offset[length] + (window >> (16 - length)) -
						tables->first_code[length]) & 0xFF];
			}
			exp_pack |= u64{symbols} << (8 * done);
			bits <<= length, held -= length, done += 1 + pair;
		}
#ifdef __CUDA_ARCH__
		const uint2 raw = __ldcs(IXS_AT(uint2, job->verbatim_address + at));
		u64 rest = u64{raw.y} << 32 | raw.x;
		if (count == 8) {
			__stcs((uint4 *)(slab + at), make_uint4(ixs_v3_join2(exp_pack, rest),
					ixs_v3_join2(exp_pack >> 16, rest >> 16), ixs_v3_join2(exp_pack >> 32, rest >> 32),
					ixs_v3_join2(exp_pack >> 48, rest >> 48)));
			continue;
		}
#else
		u64 rest = *IXS_AT(u64, job->verbatim_address + at);
#endif
		for (u32 k = 0; k < count; ++k)
			slab[at + k] = u16(ixs_v3_join2(exp_pack >> 8 * k, rest >> 8 * k));
	}
	return fault | (next * 32 - held > info.lane_words * 32u);
}

#ifdef IXS_V5_HOST_IMPLEMENTATION
#include <algorithm>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

/* Package-merge. Unused symbols get length 0. */
static void compute_limited_code_lengths(const u64 histogram[256], u8 lengths[256]) {
	std::vector<std::pair<u64, u32>> leaves, rows[kMaxCodeBits]; /* weight, symbol */
	for (u32 s = 0; s < 256; ++s)
		if (histogram[s]) leaves.push_back({histogram[s], s});
	for (u32 l = 0; l < kMaxCodeBits; ++l) {
		rows[l] = leaves;
		for (size_t i = 1; l && i < rows[l - 1].size(); i += 2) /* 256: a pair */
			rows[l].push_back({rows[l - 1][i - 1].first + rows[l - 1][i].first, 256});
		std::sort(rows[l].begin(), rows[l].end());
	}
	size_t taken = std::max<size_t>(1, 2 * leaves.size() - 2);
	for (u32 l = kMaxCodeBits; l-- > 0;) {
		size_t pairs = 0;
		for (size_t i = 0; i < taken; ++i)
			rows[l][i].second == 256 ? ++pairs : ++lengths[rows[l][i].second];
		taken = 2 * pairs;
	}
}

static void build_v3_tables(const u8 lengths[256], u32 codes[256], IxsV3Tables *t) {
	for (u32 l = 1, code = 0, rank = 0; l <= kMaxCodeBits; ++l) {
		t->first_code[l] = code <<= 1;
		t->symbol_offset[l] = rank;
		for (u32 s = 0; s < 256; ++s)
			if (lengths[s] == l) {
				t->symbols[rank++] = u8(s);
				codes[s] = code++;
			}
		t->limit[l] = code << (16 - l);
	}
	for (u32 i = 0; i < kFastLutSize; ++i)
		for (u32 l = 1, used = 0, n = 0; n < 2 && used + l <= kFastLutBits; ++l) {
			u32 window = (i << (16 - kFastLutBits) << used) & 0xFFFF;
			if (window < t->limit[l]) {
				u32 rank = t->symbol_offset[l] + (window >> (16 - l)) - t->first_code[l];
				t->fast_lut2[i] += t->symbols[rank] << 8 * n | (n ? 0 : l << 16) | l << 20 | 1 << 24;
				++n, used += l, l = 0;
			}
		}
}

/* The only valid header for these counts. */
static IxsV3Header ixs_v3_plan(u64 count, u64 rows) {
	auto align = [](u64 bytes) { return (bytes + 255) / 256 * 256; };
	u64 chunks = (count + kChunkElements - 1) / kChunkElements;
	u64 infos = align(sizeof(IxsV3Header) + sizeof(IxsV3Tables));
	u64 verbatim = align(infos + chunks * sizeof(IxsV3ChunkInfo));
	u64 stream = align(verbatim + count);
	return {kIxsV3Magic, kIxsV3Version, count, align(stream + 128 * rows + 4 * kGuardWords),
					chunks, sizeof(IxsV3Header), infos, verbatim, stream};
}

static u16 ixs_v3_elements(u64 count, u64 chunk) {
	return u16(std::min<u64>(count - chunk * kChunkElements, kChunkElements));
}

struct IxsPinnedStagingWorker {
	struct Copy { void *target; const void *source; u64 bytes; };
	std::mutex lock;
	std::condition_variable_any changed;
	std::deque<Copy> queue;
	u64 pending{};
	std::vector<std::jthread> pool; /* destroyed first: finishes the queue, then joins */
};

extern "C" {
u32 ixs_v5_abi_version() { return kIxsV5AbiVersion; }

void ixs_v5_struct_sizes(u32 sizes[4]) {
	u32 all[] = {
			sizeof(IxsV3Header), sizeof(IxsV3Tables), sizeof(IxsV3ChunkInfo), sizeof(IxsV3DecodeJob)};
	memcpy(sizes, all, sizeof all);
}

/* Payloads are 16-byte aligned. 4 * count + 32768 bytes suffice. */
i32 ixs_v3_encode_bf16_mt(const u16 *bits, u64 count, u8 *payload, u64 capacity, u32 threads,
		u64 *written)
try {
	if (!bits || !payload || !written || !count || count >> 36 || !threads || threads > 256 ||
			uintptr_t(payload) % 16)
		return IXS_ARGUMENT;
	/* Chunks are coded at their largest size, 64 rows of 128 bytes, then moved down. */
	IxsV3Header head = ixs_v3_plan(count, ixs_v3_plan(count, 0).chunk_count * 64);
	if (capacity < head.total_bytes) return IXS_CAPACITY;
	memset(payload, 0, head.total_bytes);
	u64 histogram[256] = {};
	for (u64 i = 0; i < count; ++i) ++histogram[bits[i] >> 7 & 0xFF];
	u32 codes[256];
	u8 lengths[256] = {};
	u8 *verbatim = payload + head.verbatim_offset, *stream = payload + head.stream_offset;
	auto *infos = IXS_AT(IxsV3ChunkInfo, payload + head.chunk_offset);
	compute_limited_code_lengths(histogram, lengths);
	build_v3_tables(lengths, codes, IXS_AT(IxsV3Tables, payload + head.tables_offset));

	auto encode = [&](u64 begin, u64 end) {
		for (u64 i = begin * kLanes; i < end * kLanes; ++i) {
			u64 chunk = i / kLanes, lane = i % kLanes;
			u16 elements = ixs_v3_elements(count, chunk);
			u32 *words = IXS_AT(u32, stream + chunk * 8192) + lane, used = 0;
			for (u32 at = lane * kVecWidth; at < elements; at += at % 8 < 7 ? 1 : 249) {
				u64 from = chunk * kChunkElements + at;
				verbatim[from] = u8((bits[from] >> 8 & 0x80) | (bits[from] & 0x7F));
				u32 s = bits[from] >> 7 & 0xFF, word = used / 32 * kLanes;
				u64 code = u64{codes[s]} << (64 - lengths[s] - used % 32);
				words[word] |= u32(code >> 32);
				if (u32(code)) words[word + kLanes] = u32(code);
				used += lengths[s];
			}
			infos[chunk] = {0, std::max(infos[chunk].lane_words, u16((used + 31) / 32)), elements};
		}
	};
	for (std::vector<std::jthread> pool; pool.size() < threads;) {
		u64 t = pool.size(), n = head.chunk_count;
		pool.emplace_back(encode, n * t / threads, n * (t + 1) / threads);
	}
	u32 rows = 0;
	for (u64 c = 0; c < head.chunk_count; rows += infos[c++].lane_words) {
		infos[c].row_offset = rows;
		memmove(stream + u64{rows} * 128, stream + c * 8192, infos[c].lane_words * 128);
	}
	head = ixs_v3_plan(count, rows);
	memcpy(payload, &head, sizeof head);
	stream += u64{rows} * 128;
	memset(stream, 0, size_t(payload + head.total_bytes - stream));
	*written = head.total_bytes;
	return IXS_OK;
} catch (...) { return IXS_RESOURCE; }

/* Check the layout and describe the payload as if at address. */
i32 ixs_v3_describe(const u8 *payload, u64 size, u64 address, IxsV3DecodeJob *job) {
	if (!payload || !job || uintptr_t(payload) % 16 || address % 16) return IXS_ARGUMENT;
	if (size < sizeof(IxsV3Header)) return IXS_SIZE;
	IxsV3Header head = *IXS_AT(IxsV3Header, payload);
	if (head.magic != kIxsV3Magic || head.version != kIxsV3Version) return IXS_MAGIC;
	u64 count = head.element_count;
	IxsV3Header plan = ixs_v3_plan(count, 0);
	if (head.total_bytes != size || !count || count >= size || plan.total_bytes > size)
		return IXS_SIZE;
	auto *infos = IXS_AT(IxsV3ChunkInfo, payload + plan.chunk_offset);
	u64 rows = 0;
	for (u64 c = 0; c < plan.chunk_count; rows += infos[c++].lane_words)
		if (infos[c].row_offset != rows || infos[c].element_count != ixs_v3_elements(count, c))
			return IXS_OFFSET;
	plan = ixs_v3_plan(count, rows);
	if (memcmp(&plan, &head, sizeof head)) return IXS_OFFSET;
	*job = {count, head.chunk_count, address + head.tables_offset, address + head.chunk_offset,
					address + head.verbatim_offset, address + head.stream_offset, 0, 0};
	return IXS_OK;
}

i32 ixs_v3_decode_bf16_host(const u8 *payload, u64 size, u16 *slab, u64 slab_elements) {
	IxsV3DecodeJob job;
	if (i32 status = ixs_v3_describe(payload, size, uintptr_t(payload), &job)) return status;
	if (!slab || slab_elements < job.element_count) return IXS_CAPACITY;
	job.slab_address = uintptr_t(slab);
	for (u64 i = 0; i < job.chunk_count * kLanes; ++i)
		if (ixs_v3_decode_lane(&job, IXS_AT(IxsV3Tables, job.tables_address), i)) return IXS_STREAM;
	return IXS_OK;
}

void ixs_staging_worker_destroy(IxsPinnedStagingWorker *worker) { delete worker; }

IxsPinnedStagingWorker *ixs_staging_worker_create(u32 threads)
try {
	if (!threads) return nullptr;
	auto worker = std::make_unique<IxsPinnedStagingWorker>();
	auto run = [w = worker.get()](std::stop_token stop) {
		std::unique_lock hold(w->lock);
		while (w->changed.wait(hold, stop, [w] { return !w->queue.empty(); })) {
			auto [target, source, bytes] = w->queue.front();
			w->queue.pop_front();
			hold.unlock();
			memcpy(target, source, bytes);
			hold.lock();
			if (--w->pending == 0) w->changed.notify_all();
		}
	};
	while (worker->pool.size() < threads) worker->pool.emplace_back(run);
	return worker.release();
} catch (...) { return nullptr; }

/* Buffers must stay valid until wait returns. */
i32 ixs_staging_worker_copy_batch_async(IxsPinnedStagingWorker *worker, void *const *targets,
		const void *const *sources, const u64 *bytes, u32 count)
try {
	if (!worker || !targets || !sources || !bytes) return IXS_ARGUMENT;
	const std::lock_guard hold(worker->lock);
	worker->changed.notify_all();
	for (u32 i = 0; i < count; ++i, ++worker->pending)
		worker->queue.push_back({targets[i], sources[i], bytes[i]});
	return IXS_OK;
} catch (...) { return IXS_RESOURCE; }

i32 ixs_staging_worker_wait(IxsPinnedStagingWorker *worker) {
	if (!worker) return IXS_ARGUMENT;
	std::unique_lock hold(worker->lock);
	worker->changed.wait(hold, [worker] { return !worker->pending; });
	return IXS_OK;
}
}
#endif
