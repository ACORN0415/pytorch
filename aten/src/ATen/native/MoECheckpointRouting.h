#pragma once

#include <ATen/core/Tensor.h>
#include <c10/util/Exception.h>

// Token-window checkpoint routing for top-k Mixture-of-Experts layers.
// See torch/nn/_moe_routing.py for the format and the reference semantics.

namespace at::native::moe_routing {

// Running counts are uint16 and restart every kSegmentTokens tokens. The
// count before each later segment is an int32 stored as two uint16 rows (low,
// high) after the window rows of the checkpoints.
constexpr int64_t kSegmentTokens = 65536;
constexpr int64_t kMaxTokens = 1 << 24;
constexpr int64_t kMaxExperts = 256;
constexpr int64_t kMaxTopK = 32;

inline int64_t num_windows(int64_t tokens, int64_t window_tokens) {
  return (tokens + window_tokens - 1) / window_tokens;
}

inline int64_t checkpoint_rows(int64_t tokens, int64_t window_tokens) {
  const auto segments = (tokens + kSegmentTokens - 1) / kSegmentTokens;
  return num_windows(tokens, window_tokens) - 1 + 2 * (segments - 1);
}

inline void check_expert_ids(
    const Tensor& expert_ids,
    int64_t num_experts,
    int64_t window_tokens) {
  TORCH_CHECK(
      expert_ids.dim() == 2,
      "expert_ids must be 2D (tokens, top_k), got ",
      expert_ids.dim(),
      "D");
  TORCH_CHECK(
      expert_ids.scalar_type() == kInt || expert_ids.scalar_type() == kLong,
      "expert_ids must be int32 or int64, got ",
      expert_ids.scalar_type());
  const auto tokens = expert_ids.size(0);
  const auto top_k = expert_ids.size(1);
  TORCH_CHECK(
      num_experts >= 1 && num_experts <= kMaxExperts,
      "num_experts must be in [1, ",
      kMaxExperts,
      "], got ",
      num_experts);
  TORCH_CHECK(
      tokens >= 1 && tokens <= kMaxTokens,
      "the number of tokens must be in [1, ",
      kMaxTokens,
      "], got ",
      tokens);
  TORCH_CHECK(
      top_k >= 1 && top_k <= std::min(kMaxTopK, num_experts),
      "top_k must be in [1, min(",
      kMaxTopK,
      ", num_experts)], got ",
      top_k);
  TORCH_CHECK(
      window_tokens == 32 || window_tokens == 64 || window_tokens == 128 ||
          window_tokens == 256 || window_tokens == 512,
      "window_tokens must be one of (32, 64, 128, 256, 512), got ",
      window_tokens);
}

inline void check_route(
    const Tensor& expert_ids,
    const Tensor& offsets,
    const Tensor& checkpoints,
    int64_t window_tokens) {
  check_expert_ids(expert_ids, offsets.numel(), window_tokens);
  TORCH_CHECK(offsets.dim() == 1, "offsets must be 1D");
  TORCH_CHECK(
      offsets.scalar_type() == kInt,
      "offsets must be int32, got ",
      offsets.scalar_type());
  const auto rows = checkpoint_rows(expert_ids.size(0), window_tokens);
  TORCH_CHECK(
      checkpoints.dim() == 2 && checkpoints.size(0) == rows &&
          checkpoints.size(1) == offsets.numel(),
      "checkpoints must have shape (",
      rows,
      ", ",
      offsets.numel(),
      "), got ",
      checkpoints.sizes());
  TORCH_CHECK(
      checkpoints.scalar_type() == kUInt16,
      "checkpoints must be uint16, got ",
      checkpoints.scalar_type());
  TORCH_CHECK(
      offsets.device() == expert_ids.device() &&
          checkpoints.device() == expert_ids.device(),
      "offsets and checkpoints must be on the device of expert_ids");
}

inline void check_combine(
    const Tensor& expert_output,
    const Tensor& expert_ids,
    const Tensor& probs) {
  TORCH_CHECK(expert_output.dim() == 2, "expert_output must be 2D");
  TORCH_CHECK(
      expert_output.size(0) == expert_ids.numel(),
      "expert_output must have ",
      expert_ids.numel(),
      " rows (tokens * top_k), got ",
      expert_output.size(0));
  TORCH_CHECK(
      expert_output.size(1) <= 1 || expert_output.stride(1) == 1,
      "expert_output rows must be contiguous");
  TORCH_CHECK(
      probs.sizes() == expert_ids.sizes(),
      "probs must have shape ",
      expert_ids.sizes(),
      ", got ",
      probs.sizes());
  TORCH_CHECK(probs.is_floating_point(), "probs must be floating point");
  TORCH_CHECK(
      expert_output.device() == expert_ids.device() &&
          probs.device() == expert_ids.device(),
      "expert_output and probs must be on the device of expert_ids");
}

inline void check_combine_grad(
    const Tensor& grad_output,
    const Tensor& expert_output,
    const Tensor& expert_ids) {
  TORCH_CHECK(
      grad_output.dim() == 2 && grad_output.size(0) == expert_ids.size(0) &&
          grad_output.size(1) == expert_output.size(1),
      "grad_output must have shape (",
      expert_ids.size(0),
      ", ",
      expert_output.size(1),
      "), got ",
      grad_output.sizes());
  TORCH_CHECK(
      grad_output.scalar_type() == expert_output.scalar_type(),
      "grad_output must have the dtype of expert_output");
  TORCH_CHECK(
      grad_output.device() == expert_ids.device(),
      "grad_output must be on the device of expert_ids");
}

} // namespace at::native::moe_routing
