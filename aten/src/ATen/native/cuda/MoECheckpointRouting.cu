#define TORCH_ASSERT_ONLY_METHOD_OPERATORS
#include <ATen/core/Tensor.h>
#include <ATen/Dispatch.h>
#include <ATen/cuda/CUDAContext.h>
#include <ATen/cuda/DeviceUtils.cuh>
#include <ATen/cuda/cub.cuh>
#include <ATen/native/MoECheckpointRouting.h>
#include <c10/cuda/CUDAGuard.h>

#include <algorithm>

#ifndef AT_PER_OPERATOR_HEADERS
#include <ATen/Functions.h>
#include <ATen/NativeFunctions.h>
#else
#include <ATen/ops/_moe_checkpoint_combine_backward_native.h>
#include <ATen/ops/_moe_checkpoint_combine_native.h>
#include <ATen/ops/_moe_map_combine_native.h>
#include <ATen/ops/_moe_checkpoint_permute_native.h>
#include <ATen/ops/_moe_checkpoint_route_native.h>
#include <ATen/ops/empty.h>
#endif

namespace at::native {

namespace {

constexpr int kThreads = 256;
constexpr int kCountThreads = 1024;
constexpr int kMaxTileRoutes = 1024;
constexpr int kCombineTileTokens = 8;
// One output column per thread.
constexpr int kCombineThreads = 128;

using BlockScan = ROCM_HIPCUB(at_cuda_detail::cub)::
    BlockScan<int32_t, kThreads, ROCM_HIPCUB(at_cuda_detail::cub)::BLOCK_SCAN_WARP_SCANS>;

// Per-window expert histogram, accumulated in one shared histogram per warp
// to spread atomic contention. The last window's counts go to the ends.
template <typename index_t>
__global__ void window_counts_kernel(
    const index_t* __restrict__ ids,
    uint16_t* __restrict__ checkpoints,
    int32_t* __restrict__ ends,
    int64_t routes,
    int32_t experts,
    int64_t window_routes,
    int64_t windows) {
  __shared__ int32_t counts[kCountThreads / C10_WARP_SIZE * moe_routing::kMaxExperts];
  const int warps = blockDim.x / C10_WARP_SIZE;
  for (int e = threadIdx.x; e < warps * experts; e += blockDim.x) {
    counts[e] = 0;
  }
  __syncthreads();
  int32_t* own = counts + threadIdx.x / C10_WARP_SIZE * experts;
  const auto start = blockIdx.x * window_routes;
  const auto end = std::min(start + window_routes, routes);
  for (auto i = start + threadIdx.x; i < end; i += blockDim.x) {
    CUDA_KERNEL_ASSERT(ids[i] >= 0 && ids[i] < experts && "expert id out of range");
    atomicAdd(&own[ids[i]], 1);
  }
  __syncthreads();
  for (int e = threadIdx.x; e < experts; e += blockDim.x) {
    int32_t total = 0;
    for (int w = 0; w < warps; ++w) {
      total += counts[w * experts + e];
    }
    if (blockIdx.x == windows - 1) {
      ends[e] = total;
    } else {
      checkpoints[blockIdx.x * experts + e] = static_cast<uint16_t>(total);
    }
  }
}

// Running sum of one expert's window counts, restarted every `group` windows;
// the count before each later segment goes to the base rows and the total to
// the expert's end count. `group` is a multiple of the chunk, so a segment's
// last boundary is the last live thread of a chunk.
__global__ void scan_checkpoints_kernel(
    uint16_t* __restrict__ checkpoints,
    int32_t* __restrict__ ends,
    int32_t experts,
    int64_t boundaries,
    int64_t group) {
  __shared__ typename BlockScan::TempStorage storage;
  const int expert = blockIdx.x;
  const auto chunk_size = std::min<int64_t>(kThreads, group);
  uint16_t* bases = checkpoints + boundaries * experts;
  int32_t before = 0;
  int32_t carry = 0;
  for (int64_t chunk = 0; chunk < boundaries; chunk += chunk_size) {
    const auto w = chunk + threadIdx.x;
    const bool live = threadIdx.x < chunk_size && w < boundaries;
    const auto address = w * experts + expert;
    int32_t value = live ? checkpoints[address] : 0;
    int32_t total;
    BlockScan(storage).InclusiveSum(value, value, total);
    __syncthreads();
    if (live) {
      const bool closes = (w + 1) % group == 0;
      checkpoints[address] = closes ? 0 : static_cast<uint16_t>(carry + value);
      if (closes) {
        const auto count = before + carry + value;
        uint16_t* base = bases + 2 * ((w + 1) / group - 1) * experts + expert;
        base[0] = static_cast<uint16_t>(count & 0xffff);
        base[experts] = static_cast<uint16_t>(count >> 16);
      }
    }
    carry += total;
    if ((chunk + chunk_size) % group == 0) {
      before += carry;
      carry = 0;
    }
  }
  if (threadIdx.x == 0) {
    ends[expert] += before + carry;
  }
}

__global__ void scan_ends_kernel(int32_t* __restrict__ ends, int32_t experts) {
  __shared__ typename BlockScan::TempStorage storage;
  int32_t value = threadIdx.x < experts ? ends[threadIdx.x] : 0;
  BlockScan(storage).InclusiveSum(value, value);
  if (threadIdx.x < experts) {
    ends[threadIdx.x] = value;
  }
}

// Reconstructs the expert-major row of every route in
// [tile_start, tile_start + tile_routes) into rows[] (shared memory):
// expert start + segment base + window checkpoint + recount of the window
// prefix before the tile + stable rank within the tile. base[] is shared scratch for experts and
// warp_base[] holds one row of experts per warp.
template <typename index_t>
__device__ void tile_rows(
    const index_t* __restrict__ ids,
    const uint16_t* __restrict__ checkpoints,
    const int32_t* __restrict__ ends,
    int64_t routes,
    int32_t experts,
    int64_t window_routes,
    int64_t segment_routes,
    int64_t tile_start,
    int32_t tile_routes,
    int32_t* base,
    int32_t* warp_base,
    int32_t* rows) {
  const auto window = tile_start / window_routes;
  const auto token_segment = tile_start / segment_routes;
  const auto base_row = (routes + window_routes - 1) / window_routes - 1 + 2 * std::max<int64_t>(token_segment - 1, 0);
  const uint16_t* bases = checkpoints + base_row * experts;
  const int warps = blockDim.x / C10_WARP_SIZE;
  const int warp = threadIdx.x / C10_WARP_SIZE;
  for (int e = threadIdx.x; e < experts; e += blockDim.x) {
    base[e] = (e > 0 ? ends[e - 1] : 0) +
        (window > 0 ? checkpoints[(window - 1) * experts + e] : 0) +
        (token_segment > 0 ? bases[e] | static_cast<int32_t>(bases[experts + e]) << 16 : 0);
  }
  for (int e = threadIdx.x; e < warps * experts; e += blockDim.x) {
    warp_base[e] = 0;
  }
  __syncthreads();
  const auto tile_end = std::min(tile_start + tile_routes, routes);
#if defined(USE_ROCM)
  for (auto i = window * window_routes + threadIdx.x; i < tile_start; i += blockDim.x) {
    atomicAdd(&base[ids[i]], 1);
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    for (auto i = tile_start; i < tile_end; ++i) {
      rows[i - tile_start] = base[ids[i]]++;
    }
  }
#else
  const unsigned lane = threadIdx.x % C10_WARP_SIZE;
  int32_t* own = warp_base + warp * experts;
  // Window prefix, counted into per-warp histograms to spread contention.
  for (auto i = window * window_routes + threadIdx.x; i < tile_start; i += blockDim.x) {
    atomicAdd(&own[ids[i]], 1);
  }
  __syncthreads();
  for (int e = threadIdx.x; e < experts; e += blockDim.x) {
    for (int w = 0; w < warps; ++w) {
      base[e] += warp_base[w * experts + e];
      warp_base[w * experts + e] = 0;
    }
  }
  __syncthreads();
  // Each warp ranks one contiguous segment of the tile; segments are scanned
  // per expert so that ranks stay stable across warps.
  const int64_t segment = ((tile_routes + warps - 1) / warps + C10_WARP_SIZE - 1) /
      C10_WARP_SIZE * C10_WARP_SIZE;
  const auto seg_start = tile_start + warp * segment;
  const auto seg_end = std::min(seg_start + segment, tile_end);
  for (auto chunk = seg_start; chunk < seg_end; chunk += C10_WARP_SIZE) {
    const auto i = chunk + lane;
    const int32_t expert = i < seg_end ? static_cast<int32_t>(ids[i]) : -1;
    const unsigned peers = __match_any_sync(0xffffffffu, expert);
    if (expert >= 0 && lane == 31 - __clz(peers)) {
      own[expert] += __popc(peers);
    }
    __syncwarp();
  }
  __syncthreads();
  for (int e = threadIdx.x; e < experts; e += blockDim.x) {
    int32_t running = base[e];
    for (int w = 0; w < warps; ++w) {
      const int32_t count = warp_base[w * experts + e];
      warp_base[w * experts + e] = running;
      running += count;
    }
  }
  __syncthreads();
  for (auto chunk = seg_start; chunk < seg_end; chunk += C10_WARP_SIZE) {
    const auto i = chunk + lane;
    const bool valid = i < seg_end;
    const int32_t expert = valid ? static_cast<int32_t>(ids[i]) : -1;
    const unsigned peers = __match_any_sync(0xffffffffu, expert);
    const int32_t row = valid ? own[expert] + __popc(peers & ((1u << lane) - 1u)) : 0;
    __syncwarp();
    if (valid) {
      rows[i - tile_start] = row;
      if (lane == 31 - __clz(peers)) {
        own[expert] += __popc(peers);
      }
    }
    __syncwarp();
  }
#endif
  __syncthreads();
}

template <typename index_t>
__global__ void permute_kernel(
    const index_t* __restrict__ ids,
    const uint16_t* __restrict__ checkpoints,
    const int32_t* __restrict__ ends,
    int32_t* __restrict__ destination,
    int64_t routes,
    int32_t experts,
    int64_t top_k,
    int64_t window_routes,
    int32_t tile_routes,
    bool expert_order) {
  __shared__ int32_t base[moe_routing::kMaxExperts];
  __shared__ int32_t warp_base[kThreads / C10_WARP_SIZE * moe_routing::kMaxExperts];
  __shared__ int32_t rows[kMaxTileRoutes];
  const int64_t tile_start = blockIdx.x * static_cast<int64_t>(tile_routes);
  tile_rows(
      ids, checkpoints, ends, routes, experts, window_routes, moe_routing::kSegmentTokens * top_k, tile_start,
      tile_routes, base, warp_base, rows);
  const auto count = std::min<int64_t>(tile_routes, routes - tile_start);
  for (int j = threadIdx.x; j < count; j += blockDim.x) {
    const auto i = tile_start + j;
    if (expert_order) {
      destination[rows[j]] = static_cast<int32_t>(i / top_k);
    } else {
      destination[i] = rows[j];
    }
  }
}

template <typename scalar_t, typename index_t, bool overlap_tokens>
__global__ void combine_kernel(
    const scalar_t* __restrict__ source,
    const index_t* __restrict__ ids,
    const uint16_t* __restrict__ checkpoints,
    const int32_t* __restrict__ ends,
    const float* __restrict__ probs,
    scalar_t* __restrict__ output,
    int64_t source_stride,
    int64_t tokens,
    int32_t experts,
    int32_t top_k,
    int64_t window_routes,
    int64_t hidden) {
  __shared__ int32_t base[moe_routing::kMaxExperts];
  __shared__ int32_t warp_base[kCombineThreads / C10_WARP_SIZE * moe_routing::kMaxExperts];
  __shared__ int32_t rows[kCombineTileTokens * moe_routing::kMaxTopK];
  const int32_t tile_routes = kCombineTileTokens * top_k;
  const int64_t first_token = blockIdx.x * static_cast<int64_t>(kCombineTileTokens);
  tile_rows(
      ids, checkpoints, ends, tokens * top_k, experts, window_routes, moe_routing::kSegmentTokens * top_k,
      first_token * top_k, tile_routes, base, warp_base, rows);
  const auto tile_tokens = std::min<int64_t>(kCombineTileTokens, tokens - first_token);
  if constexpr (overlap_tokens) {
    if (tile_tokens == kCombineTileTokens) {
    // Few blocks (decode): keep one accumulator per token so the tile's loads
    // overlap. With many blocks the extra registers cost more than they hide.
    for (int64_t c = blockIdx.y * static_cast<int64_t>(blockDim.x) + threadIdx.x; c < hidden;
         c += static_cast<int64_t>(gridDim.y) * blockDim.x) {
      float acc[kCombineTileTokens] = {};
      for (int i = 0; i < top_k; ++i) {
        float value[kCombineTileTokens];
#pragma unroll
        for (int t = 0; t < kCombineTileTokens; ++t) {
          value[t] = static_cast<float>(source[static_cast<int64_t>(rows[t * top_k + i]) * source_stride + c]);
        }
#pragma unroll
        for (int t = 0; t < kCombineTileTokens; ++t) {
          acc[t] = fmaf(value[t], probs[(first_token + t) * top_k + i], acc[t]);
        }
      }
#pragma unroll
      for (int t = 0; t < kCombineTileTokens; ++t) {
        output[(first_token + t) * hidden + c] = static_cast<scalar_t>(acc[t]);
      }
    }
    return;
    }
  }
  for (int t = 0; t < tile_tokens; ++t) {
    const auto token = first_token + t;
    for (int64_t c = blockIdx.y * static_cast<int64_t>(blockDim.x) + threadIdx.x; c < hidden;
         c += static_cast<int64_t>(gridDim.y) * blockDim.x) {
      float acc = 0.0f;
      // Slot order and fused multiply-adds define the rounding of the result.
      // Unrolling lets the row loads issue before the dependent fmaf chain.
#pragma unroll 8
      for (int i = 0; i < top_k; ++i) {
        const auto row = static_cast<int64_t>(rows[t * top_k + i]);
        acc = fmaf(static_cast<float>(source[row * source_stride + c]), probs[token * top_k + i], acc);
      }
      output[token * hidden + c] = static_cast<scalar_t>(acc);
    }
  }
}

// combine_kernel with the rows read from a stored (tokens, top_k) int32 map.
template <typename scalar_t, bool overlap_tokens>
__global__ void map_combine_kernel(
    const scalar_t* __restrict__ source,
    const int32_t* __restrict__ rows,
    const float* __restrict__ probs,
    scalar_t* __restrict__ output,
    int64_t source_stride,
    int64_t tokens,
    int32_t top_k,
    int64_t hidden) {
  const int64_t first_token = blockIdx.x * static_cast<int64_t>(kCombineTileTokens);
  const auto tile_tokens = std::min<int64_t>(kCombineTileTokens, tokens - first_token);
  if constexpr (overlap_tokens) {
    if (tile_tokens == kCombineTileTokens) {
    for (int64_t c = blockIdx.y * static_cast<int64_t>(blockDim.x) + threadIdx.x; c < hidden;
         c += static_cast<int64_t>(gridDim.y) * blockDim.x) {
      float acc[kCombineTileTokens] = {};
      for (int i = 0; i < top_k; ++i) {
        float value[kCombineTileTokens];
#pragma unroll
        for (int t = 0; t < kCombineTileTokens; ++t) {
          value[t] = static_cast<float>(
              source[static_cast<int64_t>(rows[(first_token + t) * top_k + i]) * source_stride + c]);
        }
#pragma unroll
        for (int t = 0; t < kCombineTileTokens; ++t) {
          acc[t] = fmaf(value[t], probs[(first_token + t) * top_k + i], acc[t]);
        }
      }
#pragma unroll
      for (int t = 0; t < kCombineTileTokens; ++t) {
        output[(first_token + t) * hidden + c] = static_cast<scalar_t>(acc[t]);
      }
    }
    return;
    }
  }
  for (int t = 0; t < tile_tokens; ++t) {
    const auto token = first_token + t;
    for (int64_t c = blockIdx.y * static_cast<int64_t>(blockDim.x) + threadIdx.x; c < hidden;
         c += static_cast<int64_t>(gridDim.y) * blockDim.x) {
      float acc = 0.0f;
#pragma unroll 8
      for (int i = 0; i < top_k; ++i) {
        const auto row = static_cast<int64_t>(rows[token * top_k + i]);
        acc = fmaf(static_cast<float>(source[row * source_stride + c]), probs[token * top_k + i], acc);
      }
      output[token * hidden + c] = static_cast<scalar_t>(acc);
    }
  }
}

// d expert_output[row(t, i)] = probs[t, i] * grad_output[t]. Rows are a
// permutation of the routes, so every output row is written exactly once.
template <typename scalar_t, typename index_t>
__global__ void combine_backward_input_kernel(
    const scalar_t* __restrict__ grad,
    const index_t* __restrict__ ids,
    const uint16_t* __restrict__ checkpoints,
    const int32_t* __restrict__ ends,
    const float* __restrict__ probs,
    scalar_t* __restrict__ grad_source,
    int64_t tokens,
    int32_t experts,
    int32_t top_k,
    int64_t window_routes,
    int64_t hidden) {
  __shared__ int32_t base[moe_routing::kMaxExperts];
  __shared__ int32_t warp_base[kCombineThreads / C10_WARP_SIZE * moe_routing::kMaxExperts];
  __shared__ int32_t rows[kCombineTileTokens * moe_routing::kMaxTopK];
  const int64_t first_token = blockIdx.x * static_cast<int64_t>(kCombineTileTokens);
  tile_rows(
      ids, checkpoints, ends, tokens * top_k, experts, window_routes, moe_routing::kSegmentTokens * top_k,
      first_token * top_k, kCombineTileTokens * top_k, base, warp_base, rows);
  const auto tile_tokens = std::min<int64_t>(kCombineTileTokens, tokens - first_token);
  for (int t = 0; t < tile_tokens; ++t) {
    const auto token = first_token + t;
    for (int64_t c = blockIdx.y * static_cast<int64_t>(blockDim.x) + threadIdx.x; c < hidden;
         c += static_cast<int64_t>(gridDim.y) * blockDim.x) {
      const float g = static_cast<float>(grad[token * hidden + c]);
      for (int i = 0; i < top_k; ++i) {
        const auto row = static_cast<int64_t>(rows[t * top_k + i]);
        grad_source[row * hidden + c] = static_cast<scalar_t>(probs[token * top_k + i] * g);
      }
    }
  }
}

// d probs[t, i] = dot(grad_output[t], expert_output[row(t, i)]); one warp per
// route, FP32 accumulation.
template <typename scalar_t, typename index_t>
__global__ void combine_backward_probs_kernel(
    const scalar_t* __restrict__ grad,
    const scalar_t* __restrict__ source,
    const index_t* __restrict__ ids,
    const uint16_t* __restrict__ checkpoints,
    const int32_t* __restrict__ ends,
    float* __restrict__ grad_probs,
    int64_t source_stride,
    int64_t tokens,
    int32_t experts,
    int32_t top_k,
    int64_t window_routes,
    int64_t hidden) {
  __shared__ int32_t base[moe_routing::kMaxExperts];
  __shared__ int32_t warp_base[kThreads / C10_WARP_SIZE * moe_routing::kMaxExperts];
  __shared__ int32_t rows[kCombineTileTokens * moe_routing::kMaxTopK];
  const int64_t first_token = blockIdx.x * static_cast<int64_t>(kCombineTileTokens);
  tile_rows(
      ids, checkpoints, ends, tokens * top_k, experts, window_routes, moe_routing::kSegmentTokens * top_k,
      first_token * top_k, kCombineTileTokens * top_k, base, warp_base, rows);
  const auto tile_routes = std::min<int64_t>(kCombineTileTokens, tokens - first_token) * top_k;
  const int warps = blockDim.x / C10_WARP_SIZE;
  const int lane = threadIdx.x % C10_WARP_SIZE;
  for (int j = threadIdx.x / C10_WARP_SIZE; j < tile_routes; j += warps) {
    const auto token = first_token + j / top_k;
    const auto row = static_cast<int64_t>(rows[j]);
    float acc = 0.0f;
    for (int64_t c = lane; c < hidden; c += C10_WARP_SIZE) {
      acc = fmaf(static_cast<float>(grad[token * hidden + c]), static_cast<float>(source[row * source_stride + c]), acc);
    }
    for (int offset = C10_WARP_SIZE / 2; offset > 0; offset /= 2) {
      acc += WARP_SHFL_DOWN(acc, offset);
    }
    if (lane == 0) {
      grad_probs[first_token * top_k + j] = acc;
    }
  }
}

} // namespace

std::tuple<Tensor, Tensor> _moe_checkpoint_route_cuda(
    const Tensor& expert_ids,
    int64_t num_experts,
    int64_t window_tokens) {
  moe_routing::check_expert_ids(expert_ids, num_experts, window_tokens);
  const c10::cuda::CUDAGuard guard(expert_ids.device());
  const auto ids = expert_ids.contiguous();
  const auto windows = moe_routing::num_windows(ids.size(0), window_tokens);
  const auto window_routes = window_tokens * ids.size(1);
  auto offsets = at::empty({num_experts}, ids.options().dtype(kInt));
  auto checkpoints =
      at::empty({moe_routing::checkpoint_rows(ids.size(0), window_tokens), num_experts}, ids.options().dtype(kUInt16));
  const auto stream = at::cuda::getCurrentCUDAStream();
  const auto experts = static_cast<int32_t>(num_experts);
  AT_DISPATCH_INDEX_TYPES(ids.scalar_type(), "_moe_checkpoint_route_cuda", [&] {
    window_counts_kernel<index_t><<<static_cast<unsigned>(windows), kCountThreads, 0, stream>>>(
        ids.const_data_ptr<index_t>(),
        checkpoints.mutable_data_ptr<uint16_t>(),
        offsets.mutable_data_ptr<int32_t>(),
        ids.numel(),
        experts,
        window_routes,
        windows);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  });
  if (windows > 1) {
    scan_checkpoints_kernel<<<experts, kThreads, 0, stream>>>(
        checkpoints.mutable_data_ptr<uint16_t>(),
        offsets.mutable_data_ptr<int32_t>(),
        experts,
        windows - 1,
        moe_routing::kSegmentTokens / window_tokens);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  scan_ends_kernel<<<1, kThreads, 0, stream>>>(offsets.mutable_data_ptr<int32_t>(), experts);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {offsets, checkpoints};
}

Tensor _moe_checkpoint_permute_cuda(
    const Tensor& expert_ids,
    const Tensor& offsets,
    const Tensor& checkpoints,
    int64_t window_tokens,
    bool expert_order) {
  moe_routing::check_route(expert_ids, offsets, checkpoints, window_tokens);
  const c10::cuda::CUDAGuard guard(expert_ids.device());
  const auto ids = expert_ids.contiguous();
  const auto top_k = ids.size(1);
  // Largest tile that still gives about 4 blocks per SM; larger tiles recount
  // less of the window prefix, smaller ones fill the GPU.
  const int64_t target_blocks = 4 * at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
  int64_t tile_tokens = 1;
  while (tile_tokens * 2 * top_k <= kMaxTileRoutes && tile_tokens * 2 <= window_tokens &&
         (tile_tokens < 8 || ids.size(0) / (tile_tokens * 2) >= target_blocks)) {
    tile_tokens *= 2;
  }
  const auto tile_routes = static_cast<int32_t>(tile_tokens * top_k);
  auto destination = at::empty({ids.numel()}, ids.options().dtype(kInt));
  const auto blocks = (ids.numel() + tile_routes - 1) / tile_routes;
  AT_DISPATCH_INDEX_TYPES(ids.scalar_type(), "_moe_checkpoint_permute_cuda", [&] {
    permute_kernel<index_t><<<static_cast<unsigned>(blocks), kThreads, 0, at::cuda::getCurrentCUDAStream()>>>(
        ids.const_data_ptr<index_t>(),
        checkpoints.const_data_ptr<uint16_t>(),
        offsets.const_data_ptr<int32_t>(),
        destination.mutable_data_ptr<int32_t>(),
        ids.numel(),
        static_cast<int32_t>(offsets.numel()),
        top_k,
        window_tokens * top_k,
        tile_routes,
        expert_order);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  });
  return destination;
}

Tensor _moe_checkpoint_combine_cuda(
    const Tensor& expert_output,
    const Tensor& expert_ids,
    const Tensor& probs,
    const Tensor& offsets,
    const Tensor& checkpoints,
    int64_t window_tokens) {
  moe_routing::check_route(expert_ids, offsets, checkpoints, window_tokens);
  moe_routing::check_combine(expert_output, expert_ids, probs);
  const c10::cuda::CUDAGuard guard(expert_ids.device());
  const auto ids = expert_ids.contiguous();
  const auto weights = probs.to(kFloat).contiguous();
  const auto tokens = ids.size(0);
  const auto top_k = ids.size(1);
  const auto hidden = expert_output.size(1);
  auto output = at::empty({tokens, hidden}, expert_output.options());
  if (hidden == 0) {
    return output;
  }
  // Every column block recounts its window prefix, so split columns only as far
  // as needed to fill the GPU.
  const auto token_tiles = (tokens + kCombineTileTokens - 1) / kCombineTileTokens;
  const int64_t target_blocks = 4 * at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
  const auto column_blocks = std::clamp<int64_t>(
      (target_blocks + token_tiles - 1) / token_tiles, 1, (hidden + kCombineThreads - 1) / kCombineThreads);
  const dim3 grid(static_cast<unsigned>(token_tiles), static_cast<unsigned>(column_blocks));
  AT_DISPATCH_FLOATING_TYPES_AND2(kHalf, kBFloat16, expert_output.scalar_type(), "_moe_checkpoint_combine_cuda", [&] {
    AT_DISPATCH_INDEX_TYPES(ids.scalar_type(), "_moe_checkpoint_combine_cuda", [&] {
      // Separate instantiations keep the decode path's registers out of the
      // bandwidth-bound kernel.
      auto kernel = token_tiles < target_blocks ? combine_kernel<scalar_t, index_t, true>
                                                : combine_kernel<scalar_t, index_t, false>;
      kernel<<<grid, kCombineThreads, 0, at::cuda::getCurrentCUDAStream()>>>(
          expert_output.const_data_ptr<scalar_t>(),
          ids.const_data_ptr<index_t>(),
          checkpoints.const_data_ptr<uint16_t>(),
          offsets.const_data_ptr<int32_t>(),
          weights.const_data_ptr<float>(),
          output.mutable_data_ptr<scalar_t>(),
          expert_output.stride(0),
          tokens,
          static_cast<int32_t>(offsets.numel()),
          static_cast<int32_t>(top_k),
          window_tokens * top_k,
          hidden);
      C10_CUDA_KERNEL_LAUNCH_CHECK();
    });
  });
  return output;
}

Tensor _moe_map_combine_cuda(const Tensor& expert_output, const Tensor& rows, const Tensor& probs) {
  TORCH_CHECK(rows.dim() == 2 && rows.scalar_type() == kInt, "rows must be a 2D int32 tensor");
  moe_routing::check_combine(expert_output, rows, probs);
  const c10::cuda::CUDAGuard guard(rows.device());
  const auto map = rows.contiguous();
  const auto weights = probs.to(kFloat).contiguous();
  const auto tokens = map.size(0);
  const auto top_k = map.size(1);
  const auto hidden = expert_output.size(1);
  auto output = at::empty({tokens, hidden}, expert_output.options());
  if (hidden == 0 || tokens == 0) {
    return output;
  }
  const auto token_tiles = (tokens + kCombineTileTokens - 1) / kCombineTileTokens;
  const int64_t target_blocks = 4 * at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
  const auto column_blocks = std::clamp<int64_t>(
      (target_blocks + token_tiles - 1) / token_tiles, 1, (hidden + kCombineThreads - 1) / kCombineThreads);
  const dim3 grid(static_cast<unsigned>(token_tiles), static_cast<unsigned>(column_blocks));
  AT_DISPATCH_FLOATING_TYPES_AND2(kHalf, kBFloat16, expert_output.scalar_type(), "_moe_map_combine_cuda", [&] {
    auto kernel = token_tiles < target_blocks ? map_combine_kernel<scalar_t, true>
                                              : map_combine_kernel<scalar_t, false>;
    kernel<<<grid, kCombineThreads, 0, at::cuda::getCurrentCUDAStream()>>>(
        expert_output.const_data_ptr<scalar_t>(),
        map.const_data_ptr<int32_t>(),
        weights.const_data_ptr<float>(),
        output.mutable_data_ptr<scalar_t>(),
        expert_output.stride(0),
        tokens,
        static_cast<int32_t>(top_k),
        hidden);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  });
  return output;
}

std::tuple<Tensor, Tensor> _moe_checkpoint_combine_backward_cuda(
    const Tensor& grad_output,
    const Tensor& expert_output,
    const Tensor& expert_ids,
    const Tensor& probs,
    const Tensor& offsets,
    const Tensor& checkpoints,
    int64_t window_tokens,
    std::array<bool, 2> output_mask) {
  moe_routing::check_route(expert_ids, offsets, checkpoints, window_tokens);
  moe_routing::check_combine(expert_output, expert_ids, probs);
  moe_routing::check_combine_grad(grad_output, expert_output, expert_ids);
  const c10::cuda::CUDAGuard guard(expert_ids.device());
  const auto ids = expert_ids.contiguous();
  const auto grad = grad_output.contiguous();
  const auto tokens = ids.size(0);
  const auto top_k = ids.size(1);
  const auto hidden = expert_output.size(1);
  const auto token_tiles = (tokens + kCombineTileTokens - 1) / kCombineTileTokens;
  const auto stream = at::cuda::getCurrentCUDAStream();
  Tensor grad_expert_output;
  Tensor grad_probs;
  if (output_mask[0]) {
    grad_expert_output = at::empty({expert_output.size(0), hidden}, expert_output.options());
  }
  if (output_mask[1]) {
    grad_probs = at::empty(probs.sizes(), probs.options().dtype(kFloat));
  }
  if (hidden == 0) {
    if (output_mask[1]) {
      grad_probs.zero_();
      grad_probs = grad_probs.to(probs.scalar_type());
    }
    return {grad_expert_output, grad_probs};
  }
  const auto weights = probs.to(kFloat).contiguous();
  AT_DISPATCH_FLOATING_TYPES_AND2(
      kHalf, kBFloat16, expert_output.scalar_type(), "_moe_checkpoint_combine_backward_cuda", [&] {
        AT_DISPATCH_INDEX_TYPES(ids.scalar_type(), "_moe_checkpoint_combine_backward_cuda", [&] {
          if (output_mask[0]) {
            const int64_t target_blocks = 4 * at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
            const auto column_blocks = std::clamp<int64_t>(
                (target_blocks + token_tiles - 1) / token_tiles, 1, (hidden + kCombineThreads - 1) / kCombineThreads);
            const dim3 grid(static_cast<unsigned>(token_tiles), static_cast<unsigned>(column_blocks));
            combine_backward_input_kernel<scalar_t, index_t><<<grid, kCombineThreads, 0, stream>>>(
                grad.const_data_ptr<scalar_t>(),
                ids.const_data_ptr<index_t>(),
                checkpoints.const_data_ptr<uint16_t>(),
                offsets.const_data_ptr<int32_t>(),
                weights.const_data_ptr<float>(),
                grad_expert_output.mutable_data_ptr<scalar_t>(),
                tokens,
                static_cast<int32_t>(offsets.numel()),
                static_cast<int32_t>(top_k),
                window_tokens * top_k,
                hidden);
            C10_CUDA_KERNEL_LAUNCH_CHECK();
          }
          if (output_mask[1]) {
            combine_backward_probs_kernel<scalar_t, index_t><<<static_cast<unsigned>(token_tiles), kThreads, 0, stream>>>(
                grad.const_data_ptr<scalar_t>(),
                expert_output.const_data_ptr<scalar_t>(),
                ids.const_data_ptr<index_t>(),
                checkpoints.const_data_ptr<uint16_t>(),
                offsets.const_data_ptr<int32_t>(),
                grad_probs.mutable_data_ptr<float>(),
                expert_output.stride(0),
                tokens,
                static_cast<int32_t>(offsets.numel()),
                static_cast<int32_t>(top_k),
                window_tokens * top_k,
                hidden);
            C10_CUDA_KERNEL_LAUNCH_CHECK();
          }
        });
      });
  if (output_mask[1]) {
    grad_probs = grad_probs.to(probs.scalar_type());
  }
  return {grad_expert_output, grad_probs};
}

} // namespace at::native
