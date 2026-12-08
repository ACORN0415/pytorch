#define TORCH_ASSERT_ONLY_METHOD_OPERATORS
#include <ATen/core/Tensor.h>
#include <ATen/Dispatch.h>
#include <ATen/native/MoECheckpointRouting.h>
#include <c10/util/irange.h>

#ifndef AT_PER_OPERATOR_HEADERS
#include <ATen/Functions.h>
#include <ATen/NativeFunctions.h>
#else
#include <ATen/ops/_moe_checkpoint_combine_backward_native.h>
#include <ATen/ops/_moe_checkpoint_combine_native.h>
#include <ATen/ops/_moe_checkpoint_permute_native.h>
#include <ATen/ops/_moe_checkpoint_route_native.h>
#include <ATen/ops/empty.h>
#endif

#include <algorithm>
#include <array>
#include <cmath>
#include <vector>

namespace at::native {

namespace {

// Expert-major row of every flattened (token, slot), stable in token order.
template <typename index_t>
std::vector<int32_t> stable_rows(const Tensor& expert_ids, int64_t num_experts) {
  const auto ids = expert_ids.contiguous();
  const auto* id = ids.const_data_ptr<index_t>();
  const auto routes = ids.numel();
  std::vector<int32_t> next(num_experts, 0);
  for (const auto i : c10::irange(routes)) {
    TORCH_CHECK(id[i] >= 0 && id[i] < num_experts, "expert id ", id[i], " is out of range for ", num_experts, " experts");
    next[id[i]]++;
  }
  int32_t start = 0;
  for (auto& n : next) {
    const auto count = n;
    n = start;
    start += count;
  }
  std::vector<int32_t> rows(routes);
  for (const auto i : c10::irange(routes)) {
    rows[i] = next[id[i]]++;
  }
  return rows;
}

std::vector<int32_t> stable_rows(const Tensor& expert_ids, int64_t num_experts) {
  return AT_DISPATCH_INDEX_TYPES(expert_ids.scalar_type(), "moe_stable_rows", [&] {
    return stable_rows<index_t>(expert_ids, num_experts);
  });
}

} // namespace

std::tuple<Tensor, Tensor> _moe_checkpoint_route_cpu(
    const Tensor& expert_ids,
    int64_t num_experts,
    int64_t window_tokens) {
  moe_routing::check_expert_ids(expert_ids, num_experts, window_tokens);
  const auto tokens = expert_ids.size(0);
  const auto top_k = expert_ids.size(1);
  const auto windows = moe_routing::num_windows(tokens, window_tokens);
  auto offsets = at::empty({num_experts}, expert_ids.options().dtype(kInt));
  auto checkpoints = at::empty(
      {moe_routing::checkpoint_rows(tokens, window_tokens), num_experts}, expert_ids.options().dtype(kUInt16));
  AT_DISPATCH_INDEX_TYPES(expert_ids.scalar_type(), "_moe_checkpoint_route_cpu", [&] {
    const auto ids = expert_ids.contiguous();
    const auto* id = ids.const_data_ptr<index_t>();
    auto* checkpoint = checkpoints.mutable_data_ptr<uint16_t>();
    std::vector<int32_t> running(num_experts, 0);
    std::vector<int32_t> before(num_experts, 0);
    const auto window_routes = window_tokens * top_k;
    const auto group = moe_routing::kSegmentTokens / window_tokens;
    for (const auto i : c10::irange(ids.numel())) {
      if (i > 0 && i % window_routes == 0) {
        const auto window = i / window_routes;
        if (window % group == 0) {
          auto* base = checkpoint + (windows - 1 + 2 * (window / group - 1)) * num_experts;
          for (const auto e : c10::irange(num_experts)) {
            base[e] = static_cast<uint16_t>(running[e] & 0xffff);
            base[num_experts + e] = static_cast<uint16_t>(running[e] >> 16);
          }
          before = running;
        }
        for (const auto e : c10::irange(num_experts)) {
          checkpoint[(window - 1) * num_experts + e] =
              static_cast<uint16_t>(running[e] - before[e]);
        }
      }
      TORCH_CHECK(id[i] >= 0 && id[i] < num_experts, "expert id ", id[i], " is out of range for ", num_experts, " experts");
      running[id[i]]++;
    }
    auto* offset = offsets.mutable_data_ptr<int32_t>();
    int32_t end = 0;
    for (const auto e : c10::irange(num_experts)) {
      end += running[e];
      offset[e] = end;
    }
  });
  return {offsets, checkpoints};
}

Tensor _moe_checkpoint_permute_cpu(
    const Tensor& expert_ids,
    const Tensor& offsets,
    const Tensor& checkpoints,
    int64_t window_tokens,
    bool expert_order) {
  moe_routing::check_route(expert_ids, offsets, checkpoints, window_tokens);
  const auto rows = stable_rows(expert_ids, offsets.numel());
  const auto top_k = expert_ids.size(1);
  auto destination = at::empty({expert_ids.numel()}, expert_ids.options().dtype(kInt));
  auto* out = destination.mutable_data_ptr<int32_t>();
  for (const auto i : c10::irange(expert_ids.numel())) {
    if (expert_order) {
      out[rows[i]] = static_cast<int32_t>(i / top_k);
    } else {
      out[i] = rows[i];
    }
  }
  return destination;
}

Tensor _moe_checkpoint_combine_cpu(
    const Tensor& expert_output,
    const Tensor& expert_ids,
    const Tensor& probs,
    const Tensor& offsets,
    const Tensor& checkpoints,
    int64_t window_tokens) {
  moe_routing::check_route(expert_ids, offsets, checkpoints, window_tokens);
  moe_routing::check_combine(expert_output, expert_ids, probs);
  const auto rows = stable_rows(expert_ids, offsets.numel());
  const auto tokens = expert_ids.size(0);
  const auto top_k = expert_ids.size(1);
  const auto hidden = expert_output.size(1);
  auto output = at::empty({tokens, hidden}, expert_output.options());
  if (hidden == 0) {
    return output;
  }
  const auto weights = probs.to(kFloat).contiguous();
  const auto* weight = weights.const_data_ptr<float>();
  AT_DISPATCH_FLOATING_TYPES_AND2(
      kHalf, kBFloat16, expert_output.scalar_type(), "_moe_checkpoint_combine_cpu", [&] {
        const auto* source = expert_output.const_data_ptr<scalar_t>();
        const auto stride = expert_output.stride(0);
        auto* out = output.mutable_data_ptr<scalar_t>();
        std::vector<float> acc(hidden);
        for (const auto t : c10::irange(tokens)) {
          std::fill(acc.begin(), acc.end(), 0.0f);
          // Slot order matches the CUDA kernel's fused multiply-adds.
          for (const auto i : c10::irange(top_k)) {
            const auto* row = source + rows[t * top_k + i] * stride;
            const auto w = weight[t * top_k + i];
            for (const auto c : c10::irange(hidden)) {
              acc[c] = std::fma(static_cast<float>(row[c]), w, acc[c]);
            }
          }
          for (const auto c : c10::irange(hidden)) {
            out[t * hidden + c] = static_cast<scalar_t>(acc[c]);
          }
        }
      });
  return output;
}

std::tuple<Tensor, Tensor> _moe_checkpoint_combine_backward_cpu(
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
  const auto rows = stable_rows(expert_ids, offsets.numel());
  const auto tokens = expert_ids.size(0);
  const auto top_k = expert_ids.size(1);
  const auto hidden = expert_output.size(1);
  const auto grad = grad_output.contiguous();
  const auto weights = probs.to(kFloat).contiguous();
  const auto* weight = weights.const_data_ptr<float>();
  Tensor grad_expert_output;
  Tensor grad_probs;
  if (output_mask[0]) {
    grad_expert_output = at::empty({expert_output.size(0), hidden}, expert_output.options());
  }
  if (output_mask[1]) {
    grad_probs = at::empty(probs.sizes(), probs.options().dtype(kFloat));
  }
  AT_DISPATCH_FLOATING_TYPES_AND2(
      kHalf, kBFloat16, expert_output.scalar_type(), "_moe_checkpoint_combine_backward_cpu", [&] {
        const auto* g = grad.const_data_ptr<scalar_t>();
        const auto* source = expert_output.const_data_ptr<scalar_t>();
        const auto stride = expert_output.stride(0);
        for (const auto t : c10::irange(tokens)) {
          for (const auto i : c10::irange(top_k)) {
            const auto route = t * top_k + i;
            const auto row = rows[route];
            if (output_mask[0]) {
              auto* out = grad_expert_output.mutable_data_ptr<scalar_t>() + row * hidden;
              for (const auto c : c10::irange(hidden)) {
                out[c] = static_cast<scalar_t>(weight[route] * static_cast<float>(g[t * hidden + c]));
              }
            }
            if (output_mask[1]) {
              float acc = 0.0f;
              for (const auto c : c10::irange(hidden)) {
                acc = std::fma(static_cast<float>(g[t * hidden + c]), static_cast<float>(source[row * stride + c]), acc);
              }
              grad_probs.mutable_data_ptr<float>()[route] = acc;
            }
          }
        }
      });
  if (output_mask[1]) {
    grad_probs = grad_probs.to(probs.scalar_type());
  }
  return {grad_expert_output, grad_probs};
}

} // namespace at::native
