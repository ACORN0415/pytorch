# Owner(s): ["module: nn"]
import itertools
import unittest

import torch
import torch.nn.functional as F
from torch.nn._moe_routing import (
    _reference_combine,
    _reference_permute,
    _reference_route,
    checkpoint_combine,
    checkpoint_permute,
    checkpoint_route,
)
from torch.testing._internal.common_cuda import SM80OrLater, TEST_CUDA
from torch.testing._internal.common_device_type import (
    dtypes,
    instantiate_device_type_tests,
)
from torch.testing._internal.common_utils import (
    HardwareClassification,
    parametrize,
    run_tests,
    TestCase,
)


def _router_ids(tokens, experts, top_k, *, device, clustered=False, seed=0):
    g = torch.Generator().manual_seed(seed)
    scores = torch.rand(tokens, experts, generator=g)
    if clustered:
        # Favor a rotating subset of experts in 128-token stretches.
        favored = torch.arange(tokens)[:, None] // 128 * 3 + torch.arange(top_k + 1)
        scores.scatter_add_(1, favored % experts, torch.full(favored.shape, 4.0))
    return scores.topk(top_k, dim=1).indices.to(device=device, dtype=torch.int32)


_SHAPES = [
    # tokens, experts, top_k
    (1, 1, 1),
    (1, 8, 2),
    (33, 64, 2),
    (511, 8, 2),
    (512, 8, 2),
    (513, 16, 4),
    (2048, 40, 8),
    (4099, 128, 8),
    (1025, 256, 32),
]


class TestMoECheckpointRouting(TestCase):
    hw_classification = HardwareClassification.ACCELERATOR

    def _check_route(self, ids, experts, window_tokens):
        route = checkpoint_route(ids, experts, window_tokens=window_tokens)
        ref_offsets, ref_checkpoints = _reference_route(
            ids.cpu(), experts, window_tokens
        )
        self.assertEqual(route.offsets.cpu(), ref_offsets, atol=0, rtol=0)
        self.assertEqual(
            route.checkpoints.cpu().to(torch.int32),
            ref_checkpoints.to(torch.int32),
            atol=0,
            rtol=0,
        )
        for expert_order in (True, False):
            self.assertEqual(
                checkpoint_permute(ids, route, expert_order=expert_order).cpu(),
                _reference_permute(ids.cpu(), expert_order),
                atol=0,
                rtol=0,
            )
        return route

    @parametrize("window_tokens", [32, 128, 512])
    @parametrize("clustered", [False, True])
    def test_route_and_maps(self, device, window_tokens, clustered):
        for tokens, experts, top_k in _SHAPES:
            with self.subTest(tokens=tokens, experts=experts, top_k=top_k):
                ids = _router_ids(
                    tokens, experts, top_k, device=device, clustered=clustered
                )
                self._check_route(ids, experts, window_tokens)

    def test_int64_ids_and_empty_experts(self, device):
        ids = _router_ids(700, 4, 2, device=device).long() * 5
        self._check_route(ids, 20, 64)

    def test_all_assignments_to_one_expert(self, device):
        ids = torch.zeros(65536, 1, dtype=torch.int32, device=device)
        route = self._check_route(ids, 4, 512)
        self.assertEqual(route.offsets.tolist(), [65536] * 4)

    @parametrize("window_tokens", [32, 512])
    def test_more_than_one_segment(self, device, window_tokens):
        for tokens in (65537, 131072, 200000):
            with self.subTest(tokens=tokens):
                ids = _router_ids(tokens, 8, 2, device=device, clustered=True)
                route = self._check_route(ids, 8, window_tokens)
                windows = (tokens + window_tokens - 1) // window_tokens
                segments = (tokens + 65535) // 65536
                self.assertEqual(route.checkpoints.shape[0], windows - 1 + 2 * (segments - 1))
                probs = torch.rand(tokens, 2, device=device)
                expert_output = torch.randn(tokens * 2, 3, device=device)
                self.assertEqual(
                    checkpoint_combine(expert_output, ids, probs, route),
                    _reference_combine(expert_output, ids, probs),
                )

    def test_one_expert_across_segments(self, device):
        ids = torch.zeros(140000, 1, dtype=torch.int32, device=device)
        route = self._check_route(ids, 4, 512)
        self.assertEqual(route.offsets.tolist(), [140000] * 4)

    def test_metadata_size(self, device):
        ids = _router_ids(2048, 32, 8, device=device)
        route = checkpoint_route(ids, 32, window_tokens=512)
        nbytes = route.offsets.nbytes + route.checkpoints.nbytes
        self.assertEqual(nbytes, 2 * 32 * 3 + 4 * 32)

    @dtypes(torch.float32, torch.float16, torch.bfloat16)
    def test_combine(self, device, dtype):
        for (tokens, experts, top_k), window_tokens in itertools.product(
            _SHAPES, (32, 512)
        ):
            with self.subTest(
                tokens=tokens, experts=experts, top_k=top_k, window=window_tokens
            ):
                ids = _router_ids(tokens, experts, top_k, device=device, seed=tokens)
                route = checkpoint_route(ids, experts, window_tokens=window_tokens)
                expert_output = torch.randn(
                    ids.numel(), 200, device=device, dtype=dtype
                )
                probs = torch.rand(tokens, top_k, device=device).softmax(-1).to(dtype)
                out = checkpoint_combine(expert_output, ids, probs, route)
                self.assertEqual(out.dtype, dtype)
                self.assertEqual(out, _reference_combine(expert_output, ids, probs))

    @dtypes(torch.float32, torch.bfloat16)
    def test_combine_backward(self, device, dtype):
        for (tokens, experts, top_k), window_tokens in itertools.product(
            _SHAPES, (32, 512)
        ):
            with self.subTest(
                tokens=tokens, experts=experts, top_k=top_k, window=window_tokens
            ):
                ids = _router_ids(tokens, experts, top_k, device=device, seed=tokens)
                route = checkpoint_route(ids, experts, window_tokens=window_tokens)
                source = torch.randn(ids.numel(), 72, device=device, dtype=dtype)
                probs = torch.rand(tokens, top_k, device=device).softmax(-1).to(dtype)
                grad = torch.randn(tokens, 72, device=device, dtype=dtype)
                leaves = [
                    source.clone().requires_grad_(),
                    probs.clone().requires_grad_(),
                ]
                checkpoint_combine(leaves[0], ids, leaves[1], route).backward(grad)
                ref = [source.clone().requires_grad_(), probs.clone().requires_grad_()]
                _reference_combine(ref[0], ids, ref[1]).backward(grad)
                self.assertEqual(leaves[0].grad, ref[0].grad)
                self.assertEqual(leaves[1].grad, ref[1].grad)

    def test_combine_backward_one_input(self, device):
        ids = _router_ids(100, 8, 2, device=device)
        route = checkpoint_route(ids, 8, window_tokens=32)
        source = torch.randn(ids.numel(), 16, device=device, requires_grad=True)
        probs = torch.rand(100, 2, device=device)
        checkpoint_combine(source, ids, probs, route).sum().backward()
        ref = source.detach().clone().requires_grad_()
        _reference_combine(ref, ids, probs).sum().backward()
        self.assertEqual(source.grad, ref.grad)

    def test_combine_strided_rows(self, device):
        ids = _router_ids(300, 16, 2, device=device)
        route = checkpoint_route(ids, 16, window_tokens=64)
        wide = torch.randn(ids.numel(), 96, device=device)
        expert_output = wide[:, 16:80]
        probs = torch.rand(300, 2, device=device)
        self.assertEqual(
            checkpoint_combine(expert_output, ids, probs, route),
            _reference_combine(expert_output, ids, probs),
        )

    def test_invalid_inputs(self, device):
        ids = _router_ids(64, 8, 2, device=device)
        with self.assertRaisesRegex(RuntimeError, "window_tokens"):
            checkpoint_route(ids, 8, window_tokens=100)
        with self.assertRaisesRegex(RuntimeError, "top_k"):
            checkpoint_route(ids, 1)
        with self.assertRaisesRegex(RuntimeError, "2D"):
            checkpoint_route(ids.view(-1), 8)
        with self.assertRaisesRegex(RuntimeError, "int32 or int64"):
            checkpoint_route(ids.float(), 8)
        route = checkpoint_route(ids, 8, window_tokens=32)
        with self.assertRaisesRegex(RuntimeError, "rows"):
            checkpoint_combine(
                torch.randn(10, 4, device=device),
                ids,
                torch.rand(64, 2, device=device),
                route,
            )

    def test_out_of_range_ids_cpu(self, device):
        if device != "cpu":
            self.skipTest("CUDA reports out-of-range ids with a device-side assert")
        ids = torch.tensor([[0, 9]], dtype=torch.int32)
        with self.assertRaisesRegex(RuntimeError, "out of range"):
            checkpoint_route(ids, 8)

    def test_opcheck(self, device):
        ids = _router_ids(300, 16, 2, device=device)
        route = checkpoint_route(ids, 16, window_tokens=64)
        expert_output = torch.randn(ids.numel(), 32, device=device)
        probs = torch.rand(300, 2, device=device)
        torch.library.opcheck(
            torch.ops.aten._moe_checkpoint_route.default, (ids, 16, 64)
        )
        for expert_order in (True, False):
            torch.library.opcheck(
                torch.ops.aten._moe_checkpoint_permute.default,
                (ids, route.offsets, route.checkpoints, 64, expert_order),
            )
        torch.library.opcheck(
            torch.ops.aten._moe_checkpoint_combine.default,
            (expert_output, ids, probs, route.offsets, route.checkpoints, 64),
        )
        torch.library.opcheck(
            torch.ops.aten._moe_checkpoint_combine.default,
            (
                expert_output.requires_grad_(),
                ids,
                probs.requires_grad_(),
                route.offsets,
                route.checkpoints,
                64,
            ),
        )
        torch.library.opcheck(
            torch.ops.aten._moe_checkpoint_combine_backward.default,
            (
                torch.randn(300, 32, device=device),
                expert_output.detach(),
                ids,
                probs.detach(),
                route.offsets,
                route.checkpoints,
                64,
                [True, True],
            ),
        )


@unittest.skipIf(not TEST_CUDA, "requires CUDA")
class TestMoECheckpointRoutingCUDA(TestCase):
    hw_classification = HardwareClassification.CUDA

    def test_cuda_graph_with_changing_ids(self):
        device = "cuda"
        tokens, experts, top_k, hidden = 1000, 32, 4, 64
        ids = _router_ids(tokens, experts, top_k, device=device)
        probs = torch.rand(tokens, top_k, device=device)
        expert_output = torch.randn(ids.numel(), hidden, device=device)

        def step():
            route = checkpoint_route(ids, experts, window_tokens=128)
            gather = checkpoint_permute(ids, route)
            out = checkpoint_combine(expert_output, ids, probs, route)
            return route, gather, out

        step()  # compile the kernels outside the capture
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            route, gather, out = step()
        for seed, clustered in [(1, False), (2, True), (3, False)]:
            ids.copy_(
                _router_ids(
                    tokens,
                    experts,
                    top_k,
                    device=device,
                    seed=seed,
                    clustered=clustered,
                )
            )
            graph.replay()
            ref_offsets, ref_checkpoints = _reference_route(ids.cpu(), experts, 128)
            self.assertEqual(route.offsets.cpu(), ref_offsets, atol=0, rtol=0)
            self.assertEqual(
                gather.cpu(), _reference_permute(ids.cpu(), True), atol=0, rtol=0
            )
            self.assertEqual(out, _reference_combine(expert_output, ids, probs))

    def test_torch_compile(self):
        device = "cuda"
        ids = _router_ids(700, 16, 2, device=device)
        expert_output = torch.randn(ids.numel(), 64, device=device)
        probs = torch.rand(700, 2, device=device)

        def f(ids, expert_output, probs):
            route = checkpoint_route(ids, 16, window_tokens=64)
            return checkpoint_combine(expert_output, ids, probs, route)

        compiled = torch.compile(f, fullgraph=True)
        self.assertEqual(
            compiled(ids, expert_output, probs), f(ids, expert_output, probs)
        )

    @unittest.skipIf(not SM80OrLater, "grouped_mm requires SM80 or later")
    def test_moe_layer_with_grouped_mm(self):
        device = "cuda"
        tokens, experts, top_k, hidden, inner = 777, 8, 2, 64, 128
        dtype = torch.bfloat16
        x = torch.randn(tokens, hidden, device=device, dtype=dtype)
        w1 = (
            torch.randn(experts, inner, hidden, device=device, dtype=dtype)
            / hidden**0.5
        )
        w2 = (
            torch.randn(experts, hidden, inner, device=device, dtype=dtype) / inner**0.5
        )
        logits = torch.randn(tokens, experts, device=device)
        probs, ids = logits.softmax(-1).topk(top_k, dim=-1)
        ids = ids.to(torch.int32)

        route = checkpoint_route(ids, experts, window_tokens=128)
        tokens_by_expert = checkpoint_permute(ids, route)
        h = F.grouped_mm(x[tokens_by_expert], w1.transpose(-2, -1), offs=route.offsets)
        h = F.grouped_mm(F.silu(h), w2.transpose(-2, -1), offs=route.offsets)
        out = checkpoint_combine(h, ids, probs, route)

        expected = torch.zeros(tokens, hidden, device=device, dtype=torch.float32)
        for e in range(experts):
            token, slot = (ids == e).nonzero(as_tuple=True)
            y = F.silu(x[token] @ w1[e].T) @ w2[e].T
            expected.index_add_(0, token, y.float() * probs[token, slot, None])
        self.assertEqual(out.float(), expected, atol=2e-2, rtol=2e-2)

    def test_moe_layer_backward_with_grouped_mm(self):
        device = "cuda"
        tokens, experts, top_k, hidden, inner = 333, 8, 2, 64, 128
        dtype = torch.bfloat16
        g = torch.Generator(device=device).manual_seed(0)
        x = torch.randn(tokens, hidden, device=device, dtype=dtype, generator=g)
        w1 = (
            torch.randn(experts, inner, hidden, device=device, dtype=dtype, generator=g)
            / hidden**0.5
        )
        w2 = (
            torch.randn(experts, hidden, inner, device=device, dtype=dtype, generator=g)
            / inner**0.5
        )
        logits = torch.randn(tokens, experts, device=device, generator=g)
        grad = torch.randn(tokens, hidden, device=device, dtype=dtype, generator=g)

        def layer(x, w1, w2, logits, fused):
            probs, ids = logits.softmax(-1).topk(top_k, dim=-1)
            ids = ids.to(torch.int32)
            if not fused:
                out = torch.zeros(tokens, hidden, device=device, dtype=torch.float32)
                for e in range(experts):
                    token, slot = (ids == e).nonzero(as_tuple=True)
                    y = F.silu(x[token] @ w1[e].T) @ w2[e].T
                    out = out.index_add(0, token, y.float() * probs[token, slot, None])
                return out.to(dtype)
            route = checkpoint_route(ids, experts, window_tokens=128)
            rows = checkpoint_permute(ids, route)
            h = F.grouped_mm(x[rows], w1.transpose(-2, -1), offs=route.offsets)
            h = F.grouped_mm(F.silu(h), w2.transpose(-2, -1), offs=route.offsets)
            return checkpoint_combine(h, ids, probs.to(dtype), route)

        grads = []
        for fused in (True, False):
            leaves = [t.clone().requires_grad_() for t in (x, w1, w2, logits)]
            layer(*leaves, fused).backward(grad)
            grads.append([t.grad.float() for t in leaves])
        for got, want in zip(*grads):
            self.assertEqual(got, want, atol=5e-2, rtol=5e-2)


instantiate_device_type_tests(TestMoECheckpointRouting, globals())

if __name__ == "__main__":
    run_tests()
