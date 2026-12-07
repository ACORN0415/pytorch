"""Token-window checkpoint routing for Mixture-of-Experts layers.

A top-k router produces a ``(tokens, top_k)`` tensor of expert IDs. Grouped
expert projections such as :func:`torch.nn.functional.grouped_mm` consume the
routed tokens in expert-major order, with token order preserved inside each
expert. The final reduction then needs the inverse mapping.

Instead of materializing both permutations, a checkpoint route stores only

* ``offsets``: the inclusive cumulative token count of every expert (``int32``,
  directly usable as ``offs`` of :func:`torch.nn.functional.grouped_mm`), and
* ``checkpoints``: every expert's running assignment count at each internal
  boundary of a fixed ``window_tokens`` window (``uint16``).

Both maps are reconstructed on demand from the router's own expert IDs: a
lookup tile adds its window checkpoint, a recount of the window prefix before
the tile, and a stable within-tile rank. :func:`checkpoint_combine` performs
this reconstruction inside the ordered weighted reduction and never writes the
inverse map.

For ``T`` tokens, ``E`` experts and window ``W`` the route occupies
``2 * E * (ceil(T / W) - 1) + 4 * E`` bytes, compared with ``8 * T * top_k``
bytes for explicit gather and scatter maps.
"""

from typing import NamedTuple

import torch
from torch import Tensor
from torch.utils._triton import has_triton


__all__ = [
    "CheckpointRoute",
    "checkpoint_route",
    "checkpoint_permute",
    "checkpoint_combine",
]

_WINDOW_TOKENS = (32, 64, 128, 256, 512)
_MAX_TOKENS = 65536
_MAX_EXPERTS = 256
_MAX_TOP_K = 32


class CheckpointRoute(NamedTuple):
    offsets: Tensor
    checkpoints: Tensor
    window_tokens: int


def _num_windows(tokens: int, window_tokens: int) -> int:
    return (tokens + window_tokens - 1) // window_tokens


def _check_ids(expert_ids: Tensor, num_experts: int, window_tokens: int) -> None:
    torch._check(
        expert_ids.dim() == 2,
        lambda: f"expert_ids must be 2D (tokens, top_k), got {expert_ids.dim()}D",
    )
    torch._check(
        expert_ids.dtype in (torch.int32, torch.int64),
        lambda: f"expert_ids must be int32 or int64, got {expert_ids.dtype}",
    )
    tokens, top_k = expert_ids.shape
    torch._check(
        1 <= num_experts <= _MAX_EXPERTS,
        lambda: f"num_experts must be in [1, {_MAX_EXPERTS}], got {num_experts}",
    )
    torch._check(
        1 <= tokens <= _MAX_TOKENS,
        lambda: f"the number of tokens must be in [1, {_MAX_TOKENS}], got {tokens}",
    )
    torch._check(
        1 <= top_k <= min(_MAX_TOP_K, num_experts),
        lambda: f"top_k must be in [1, min({_MAX_TOP_K}, num_experts)], got {top_k}",
    )
    torch._check(
        window_tokens in _WINDOW_TOKENS,
        lambda: f"window_tokens must be one of {_WINDOW_TOKENS}, got {window_tokens}",
    )


def _check_route(
    expert_ids: Tensor, offsets: Tensor, checkpoints: Tensor, window_tokens: int
) -> None:
    _check_ids(expert_ids, offsets.numel(), window_tokens)
    torch._check(offsets.dim() == 1, lambda: "offsets must be 1D")
    torch._check(
        offsets.dtype == torch.int32,
        lambda: f"offsets must be int32, got {offsets.dtype}",
    )
    windows = _num_windows(expert_ids.shape[0], window_tokens)
    expected = (windows - 1, offsets.numel())
    torch._check(
        tuple(checkpoints.shape) == expected,
        lambda: f"checkpoints must have shape {expected}, got {tuple(checkpoints.shape)}",
    )
    torch._check(
        checkpoints.dtype == torch.uint16,
        lambda: f"checkpoints must be uint16, got {checkpoints.dtype}",
    )
    for name, t in (("offsets", offsets), ("checkpoints", checkpoints)):
        torch._check(
            t.device == expert_ids.device,
            lambda: f"{name} must be on {expert_ids.device}, got {t.device}",
        )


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
    checkpoints = running[:-1].to(torch.int32).to(torch.uint16)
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
# Operators
# ---------------------------------------------------------------------------


@torch.library.custom_op("_moe::checkpoint_route", mutates_args=())
def _checkpoint_route_op(
    expert_ids: Tensor, num_experts: int, window_tokens: int
) -> tuple[Tensor, Tensor]:
    _check_ids(expert_ids, num_experts, window_tokens)
    return _reference_route(expert_ids, num_experts, window_tokens)


@_checkpoint_route_op.register_fake
def _(
    expert_ids: Tensor, num_experts: int, window_tokens: int
) -> tuple[Tensor, Tensor]:
    _check_ids(expert_ids, num_experts, window_tokens)
    windows = _num_windows(expert_ids.shape[0], window_tokens)
    return (
        expert_ids.new_empty(num_experts, dtype=torch.int32),
        expert_ids.new_empty((windows - 1, num_experts), dtype=torch.uint16),
    )


@torch.library.custom_op("_moe::checkpoint_permute", mutates_args=())
def _checkpoint_permute_op(
    expert_ids: Tensor,
    offsets: Tensor,
    checkpoints: Tensor,
    window_tokens: int,
    expert_order: bool,
) -> Tensor:
    _check_route(expert_ids, offsets, checkpoints, window_tokens)
    return _reference_permute(expert_ids, expert_order)


@_checkpoint_permute_op.register_fake
def _(expert_ids, offsets, checkpoints, window_tokens, expert_order):
    _check_route(expert_ids, offsets, checkpoints, window_tokens)
    return expert_ids.new_empty(expert_ids.numel(), dtype=torch.int32)


def _check_combine(expert_output: Tensor, expert_ids: Tensor, probs: Tensor) -> None:
    torch._check(expert_output.dim() == 2, lambda: "expert_output must be 2D")
    torch._check(
        expert_output.shape[0] == expert_ids.numel(),
        lambda: (
            f"expert_output must have {expert_ids.numel()} rows (tokens * top_k), "
            f"got {expert_output.shape[0]}"
        ),
    )
    torch._check(
        expert_output.stride(1) == 1, lambda: "expert_output rows must be contiguous"
    )
    torch._check(
        probs.shape == expert_ids.shape,
        lambda: f"probs must have shape {tuple(expert_ids.shape)}, got {tuple(probs.shape)}",
    )
    torch._check(probs.is_floating_point(), lambda: "probs must be floating point")


@torch.library.custom_op("_moe::checkpoint_combine", mutates_args=())
def _checkpoint_combine_op(
    expert_output: Tensor,
    expert_ids: Tensor,
    probs: Tensor,
    offsets: Tensor,
    checkpoints: Tensor,
    window_tokens: int,
) -> Tensor:
    _check_route(expert_ids, offsets, checkpoints, window_tokens)
    _check_combine(expert_output, expert_ids, probs)
    return _reference_combine(expert_output, expert_ids, probs)


@_checkpoint_combine_op.register_fake
def _(expert_output, expert_ids, probs, offsets, checkpoints, window_tokens):
    _check_route(expert_ids, offsets, checkpoints, window_tokens)
    _check_combine(expert_output, expert_ids, probs)
    return expert_output.new_empty((expert_ids.shape[0], expert_output.shape[1]))


# ---------------------------------------------------------------------------
# CUDA kernels
# ---------------------------------------------------------------------------

if has_triton():
    import triton
    import triton.language as tl

    @triton.jit
    def _max_pair(left, right):
        return tl.maximum(left, right)

    @triton.jit
    def _window_counts(
        ids,
        checkpoints,
        ends,
        size: tl.constexpr,
        experts: tl.constexpr,
        window_routes: tl.constexpr,
        windows: tl.constexpr,
        expert_block: tl.constexpr,
        window_block: tl.constexpr,
    ):
        window = tl.program_id(0)
        local = tl.arange(0, window_block)
        index = window * window_routes + local
        valid = (local < window_routes) & (index < size)
        selected = tl.load(ids + index, valid, 0).to(tl.int32)
        count = tl.histogram(selected, expert_block, mask=valid)
        expert = tl.arange(0, expert_block)
        if window == windows - 1:
            tl.store(ends + expert, count, expert < experts)
        else:
            tl.store(checkpoints + window * experts + expert, count, expert < experts)

    @triton.jit
    def _scan_checkpoints(
        checkpoints,
        ends,
        experts: tl.constexpr,
        windows: tl.constexpr,
        block: tl.constexpr,
    ):
        expert = tl.program_id(0)
        window = tl.arange(0, block)
        address = checkpoints + window * experts + expert
        count = tl.load(address, window < windows - 1, 0).to(tl.int32)
        tl.store(address, tl.cumsum(count), window < windows - 1)
        tl.store(ends + expert, tl.load(ends + expert) + tl.sum(count))

    @triton.jit
    def _scan_ends(ends, experts: tl.constexpr, block: tl.constexpr):
        expert = tl.arange(0, block)
        counts = tl.load(ends + expert, expert < experts, 0)
        tl.store(ends + expert, tl.cumsum(counts), expert < experts)

    @triton.jit
    def _stable_tile_order(
        ids,
        start,
        size: tl.constexpr,
        experts: tl.constexpr,
        tile_routes: tl.constexpr,
        tile_block: tl.constexpr,
    ):
        # Sort the tile's (expert, slot) keys and rank each slot within its expert run.
        local = tl.arange(0, tile_block)
        index = start + local
        selected = tl.load(
            ids + index, (local < tile_routes) & (index < size), experts
        ).to(tl.int32)
        order = tl.sort(selected * tile_block + local, descending=False)
        expert = order // tile_block
        slot = order % tile_block
        previous = tl.gather(expert, tl.maximum(local - 1, 0), 0)
        run_start = tl.where((local == 0) | (previous != expert), local, 0)
        before = tl.associative_scan(run_start, 0, _max_pair)
        return expert, slot, local - before

    @triton.jit
    def _checkpoint_rows(
        ids,
        checkpoints,
        ends,
        start,
        size: tl.constexpr,
        experts: tl.constexpr,
        window_routes: tl.constexpr,
        window_block: tl.constexpr,
        tile_routes: tl.constexpr,
        tile_block: tl.constexpr,
        expert_block: tl.constexpr,
    ):
        window = start // window_routes
        expert = tl.arange(0, expert_block)
        base = tl.load(ends + expert - 1, (0 < expert) & (expert < experts), 0)
        base += tl.load(
            checkpoints + (window - 1) * experts + expert,
            (window > 0) & (expert < experts),
            0,
        ).to(tl.int32)
        if tile_routes < window_routes:
            prior_routes = start % window_routes
            if prior_routes != 0:
                local = tl.arange(0, window_block)
                earlier = local < prior_routes
                prior = tl.load(ids + start - prior_routes + local, earlier, 0).to(
                    tl.int32
                )
                base += tl.histogram(prior, expert_block, mask=earlier)
        selected, slot, occurrence = _stable_tile_order(
            ids, start, size, experts, tile_routes, tile_block
        )
        lookup = tl.minimum(selected, experts - 1)
        row = tl.gather(base, lookup, 0) + occurrence
        return slot, row, selected < experts

    @triton.jit
    def _expand_checkpoints(
        ids,
        checkpoints,
        ends,
        destination,
        size: tl.constexpr,
        top_k: tl.constexpr,
        experts: tl.constexpr,
        window_routes: tl.constexpr,
        window_block: tl.constexpr,
        tile_routes: tl.constexpr,
        tile_block: tl.constexpr,
        expert_block: tl.constexpr,
        expert_order: tl.constexpr,
    ):
        start = tl.program_id(0) * tile_routes
        slot, row, valid = _checkpoint_rows(
            ids,
            checkpoints,
            ends,
            start,
            size,
            experts,
            window_routes,
            window_block,
            tile_routes,
            tile_block,
            expert_block,
        )
        if expert_order:
            tl.store(destination + row, (start + slot) // top_k, valid)
        else:
            tl.store(destination + start + slot, row, valid)

    @triton.jit
    def _combine_checkpoints(
        source,
        ids,
        checkpoints,
        ends,
        probs,
        output,
        source_stride,
        tokens: tl.constexpr,
        top_k: tl.constexpr,
        experts: tl.constexpr,
        expert_block: tl.constexpr,
        window_routes: tl.constexpr,
        window_block: tl.constexpr,
        tile_tokens: tl.constexpr,
        tile_block: tl.constexpr,
        row_bits: tl.constexpr,
        hidden: tl.constexpr,
        block: tl.constexpr,
        column_tiles: tl.constexpr,
    ):
        tile_routes: tl.constexpr = tile_tokens * top_k
        start = tl.program_id(0) * tile_routes
        slot, row, valid = _checkpoint_rows(
            ids,
            checkpoints,
            ends,
            start,
            tokens * top_k,
            experts,
            window_routes,
            window_block,
            tile_routes,
            tile_block,
            expert_block,
        )
        # Reorder the local ranks into router slot order without writing an inverse map.
        ordered = tl.sort(
            tl.where(valid, (slot << row_bits) | row, 0x7FFFFFFF), descending=False
        )
        token_in_tile = tl.arange(0, tile_tokens)
        token = tl.program_id(0) * tile_tokens + token_in_tile
        active = token < tokens
        for tile_offset in range(column_tiles):
            col = (tl.program_id(1) * column_tiles + tile_offset) * block + tl.arange(
                0, block
            )
            valid_out = active[:, None] & (col[None, :] < hidden)
            accum = tl.full((tile_tokens, block), 0, tl.float32)
            for i in tl.static_range(top_k):
                expert_row = tl.gather(ordered, token_in_tile * top_k + i, 0) & (
                    (1 << row_bits) - 1
                )
                address = (
                    source
                    + expert_row[:, None].to(tl.int64) * source_stride
                    + col[None, :]
                )
                value = tl.load(address, valid_out, 0)
                weight = tl.load(probs + token * top_k + i, active, 0)
                accum = tl.fma(
                    value.to(tl.float32), weight[:, None].to(tl.float32), accum
                )
            tl.store(
                output + token[:, None].to(tl.int64) * hidden + col[None, :],
                accum,
                valid_out,
            )

    @_checkpoint_route_op.register_kernel("cuda")
    def _(
        expert_ids: Tensor, num_experts: int, window_tokens: int
    ) -> tuple[Tensor, Tensor]:
        _check_ids(expert_ids, num_experts, window_tokens)
        ids = expert_ids.contiguous()
        tokens, top_k = ids.shape
        windows = _num_windows(tokens, window_tokens)
        checkpoints = ids.new_empty((windows - 1, num_experts), dtype=torch.uint16)
        offsets = ids.new_empty(num_experts, dtype=torch.int32)
        expert_block = triton.next_power_of_2(num_experts)
        window_routes = window_tokens * top_k
        with torch.cuda.device(ids.device):
            _window_counts[(windows,)](
                ids,
                checkpoints,
                offsets,
                ids.numel(),
                num_experts,
                window_routes,
                windows,
                expert_block,
                triton.next_power_of_2(window_routes),
            )
            if windows > 1:
                _scan_checkpoints[(num_experts,)](
                    checkpoints,
                    offsets,
                    num_experts,
                    windows,
                    triton.next_power_of_2(windows - 1),
                )
            _scan_ends[(1,)](offsets, num_experts, expert_block)
        return offsets, checkpoints

    @_checkpoint_permute_op.register_kernel("cuda")
    def _(expert_ids, offsets, checkpoints, window_tokens, expert_order):
        _check_route(expert_ids, offsets, checkpoints, window_tokens)
        ids = expert_ids.contiguous()
        top_k = ids.shape[1]
        experts = offsets.numel()
        window_routes = window_tokens * top_k
        tile_tokens = min(window_tokens, 1 << ((1024 // top_k).bit_length() - 1))
        tile_routes = tile_tokens * top_k
        destination = ids.new_empty(ids.numel(), dtype=torch.int32)
        with torch.cuda.device(ids.device):
            _expand_checkpoints[(triton.cdiv(ids.numel(), tile_routes),)](
                ids,
                checkpoints,
                offsets,
                destination,
                ids.numel(),
                top_k,
                experts,
                window_routes,
                triton.next_power_of_2(window_routes),
                tile_routes,
                triton.next_power_of_2(tile_routes),
                triton.next_power_of_2(experts),
                expert_order,
            )
        return destination

    @_checkpoint_combine_op.register_kernel("cuda")
    def _(expert_output, expert_ids, probs, offsets, checkpoints, window_tokens):
        _check_route(expert_ids, offsets, checkpoints, window_tokens)
        _check_combine(expert_output, expert_ids, probs)
        ids = expert_ids.contiguous()
        probs = probs.contiguous()
        tokens, top_k = ids.shape
        experts = offsets.numel()
        hidden = expert_output.shape[1]
        output = expert_output.new_empty((tokens, hidden))
        if hidden == 0:
            return output
        tile_tokens, block, column_tiles = 8, 128, 4
        tile_tokens = min(tile_tokens, window_tokens)
        window_routes = window_tokens * top_k
        column_tiles = min(column_tiles, triton.cdiv(hidden, block))
        with torch.cuda.device(ids.device):
            _combine_checkpoints[
                (
                    triton.cdiv(tokens, tile_tokens),
                    triton.cdiv(hidden, block * column_tiles),
                )
            ](
                expert_output,
                ids,
                checkpoints,
                offsets,
                probs,
                output,
                expert_output.stride(0),
                tokens,
                top_k,
                experts,
                triton.next_power_of_2(experts),
                window_routes,
                triton.next_power_of_2(window_routes),
                tile_tokens,
                triton.next_power_of_2(tile_tokens * top_k),
                (ids.numel() - 1).bit_length(),
                hidden,
                block,
                column_tiles,
            )
        return output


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
            Up to 65,536 tokens, 256 experts and ``top_k <= 32`` are supported.
        num_experts: number of experts.
        window_tokens: tokens per checkpoint window, one of 32, 64, 128, 256
            or 512. Larger windows store less and recount more per lookup.

    Returns:
        A :class:`CheckpointRoute`. ``offsets`` holds the inclusive cumulative
        token count per expert and can be passed as ``offs`` to
        :func:`torch.nn.functional.grouped_mm`.
    """
    offsets, checkpoints = torch.ops._moe.checkpoint_route(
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
    return torch.ops._moe.checkpoint_permute(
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
    return torch.ops._moe.checkpoint_combine(
        expert_output,
        expert_ids,
        probs,
        route.offsets,
        route.checkpoints,
        route.window_tokens,
    )
