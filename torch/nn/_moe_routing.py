"""Token-window checkpoint routing for Mixture-of-Experts layers.

A top-k router produces a ``(tokens, top_k)`` tensor of expert IDs. Grouped
expert projections such as :func:`torch.nn.functional.grouped_mm` consume the
routed tokens in expert-major order, with token order preserved inside each
expert. The final reduction then needs the inverse mapping.

Instead of materializing both permutations, a checkpoint route stores only

* ``offsets``: the inclusive cumulative token count of every expert (``int32``,
  directly usable as ``offs`` of :func:`torch.nn.functional.grouped_mm`), and
* ``checkpoints``: every expert's running assignment count at each internal
  boundary of a fixed ``window_tokens`` window (``uint16``). The count restarts
  every 65,536 tokens; for longer inputs the count before each later segment
  follows as two extra rows (low and high 16 bits).

Both maps are reconstructed on demand from the router's own expert IDs: a
lookup tile adds its window checkpoint, a recount of the window prefix before
the tile, and a stable within-tile rank. :func:`checkpoint_combine` performs
this reconstruction inside the ordered weighted reduction and never writes the
inverse map.

For ``T`` tokens, ``E`` experts and window ``W`` the route occupies
``2 * E * (ceil(T / W) - 1) + 4 * E * ceil(T / 65536)`` bytes, compared with
``8 * T * top_k`` bytes for explicit gather and scatter maps.
"""

from typing import NamedTuple

import torch
from torch import Tensor


__all__ = [
    "CheckpointRoute",
    "checkpoint_route",
    "checkpoint_permute",
    "checkpoint_combine",
]


class CheckpointRoute(NamedTuple):
    offsets: Tensor
    checkpoints: Tensor
    window_tokens: int


_SEGMENT_TOKENS = 65536


def _num_windows(tokens: int, window_tokens: int) -> int:
    return (tokens + window_tokens - 1) // window_tokens


# ---------------------------------------------------------------------------
# Reference implementation (any device). Defines the semantics of the kernels.
# ---------------------------------------------------------------------------


def _reference_route(
    expert_ids: Tensor, num_experts: int, window_tokens: int
) -> tuple[Tensor, Tensor]:
    tokens, top_k = expert_ids.shape
    windows = _num_windows(tokens, window_tokens)
    flat = expert_ids.reshape(-1).long()
    window = torch.arange(flat.numel(), device=flat.device) // (window_tokens * top_k)
    counts = torch.bincount(
        window * num_experts + flat, minlength=windows * num_experts
    ).view(windows, num_experts)
    running = counts.cumsum(0)
    offsets = running[-1].cumsum(0).to(torch.int32)
    group = _SEGMENT_TOKENS // window_tokens
    bases = running[group - 1 : windows - 1 : group]
    before = torch.cat([torch.zeros_like(running[:1]), bases]).repeat_interleave(group, 0)
    restarted = running[:-1] - before[1:windows]
    halves = torch.stack([bases & 0xFFFF, bases >> 16], 1).view(-1, num_experts)
    checkpoints = torch.cat([restarted, halves]).to(torch.int32).to(torch.uint16)
    return offsets, checkpoints


def _reference_order(expert_ids: Tensor) -> Tensor:
    return torch.sort(expert_ids.reshape(-1), stable=True).indices


def _reference_permute(expert_ids: Tensor, expert_order: bool) -> Tensor:
    order = _reference_order(expert_ids)
    if expert_order:
        return (order // expert_ids.shape[1]).to(torch.int32)
    rows = torch.empty_like(order, dtype=torch.int32)
    rows[order] = torch.arange(order.numel(), device=order.device, dtype=torch.int32)
    return rows


def _reference_combine(
    expert_output: Tensor, expert_ids: Tensor, probs: Tensor
) -> Tensor:
    tokens, top_k = expert_ids.shape
    rows = _reference_permute(expert_ids, expert_order=False).long().view(tokens, top_k)
    acc = torch.zeros(
        (tokens, expert_output.shape[1]),
        dtype=torch.float32,
        device=expert_output.device,
    )
    # Accumulate in slot order to match the kernel's fused multiply-adds.
    for i in range(top_k):
        acc = torch.addcmul(
            acc, expert_output[rows[:, i]].float(), probs[:, i, None].float()
        )
    return acc.to(expert_output.dtype)


# ---------------------------------------------------------------------------
# Public functions
# ---------------------------------------------------------------------------


def checkpoint_route(
    expert_ids: Tensor, num_experts: int, *, window_tokens: int = 512
) -> CheckpointRoute:
    r"""Build a token-window checkpoint route from top-k router expert IDs.

    Args:
        expert_ids: ``(tokens, top_k)`` ``int32`` or ``int64`` expert IDs in
            ``[0, num_experts)``. Each token must select distinct experts.
            Up to 16,777,216 tokens, 256 experts and ``top_k <= 32`` are supported.
        num_experts: number of experts.
        window_tokens: tokens per checkpoint window, one of 32, 64, 128, 256
            or 512. Larger windows store less and recount more per lookup.

    Returns:
        A :class:`CheckpointRoute`. ``offsets`` holds the inclusive cumulative
        token count per expert and can be passed as ``offs`` to
        :func:`torch.nn.functional.grouped_mm`.
    """
    offsets, checkpoints = torch._moe_checkpoint_route(
        expert_ids, num_experts, window_tokens
    )
    return CheckpointRoute(offsets, checkpoints, window_tokens)


def checkpoint_permute(
    expert_ids: Tensor, route: CheckpointRoute, *, expert_order: bool = True
) -> Tensor:
    r"""Materialize one of the two stable routing maps as ``int32``.

    With ``expert_order=True`` returns, for each expert-major row, the token it
    reads (use it to gather the expert inputs). With ``expert_order=False``
    returns, for each flattened ``(token, slot)``, its expert-major row.
    """
    return torch._moe_checkpoint_permute(
        expert_ids, route.offsets, route.checkpoints, route.window_tokens, expert_order
    )


def checkpoint_combine(
    expert_output: Tensor, expert_ids: Tensor, probs: Tensor, route: CheckpointRoute
) -> Tensor:
    r"""Weighted reduction of expert-major rows back into token order.

    Computes ``out[t] = sum_i probs[t, i] * expert_output[row(t, i)]`` with an
    FP32 accumulator in router slot order, where ``row`` is reconstructed from
    ``route`` without materializing the inverse map. The output has the dtype
    of ``expert_output``.
    """
    return torch._moe_checkpoint_combine(
        expert_output,
        expert_ids,
        probs,
        route.offsets,
        route.checkpoints,
        route.window_tokens,
    )
