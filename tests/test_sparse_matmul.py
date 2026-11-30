"""The networks' sparse matmul (cached-transpose backward) must match
torch.sparse.mm in outputs and gradients, and be faster in the backward."""

import itertools
import time
import unittest

import numpy as np
import torch
from scipy.sparse import random as sparse_random

from connectome_interpreter.activation_maximisation import (
    LinearNetwork,
    MultilayeredNetwork,
    _SparseMatmulCachedTranspose,
)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _use_torch_sparse_mm(model):
    """Make ``model`` use plain torch.sparse.mm, as the reference implementation."""
    model._sparse_matmul = lambda: (
        lambda x, W=model.effective_weights: torch.sparse.mm(W, x)
    )


class TestSparseMatmulMatchesTorch(unittest.TestCase):
    N, N_GROUPS, N_SENSORY, BATCH, LAYERS = 60, 6, 6, 3, 7

    def setUp(self):
        rng = np.random.default_rng(0)
        W = sparse_random(
            self.N, self.N, density=0.15, random_state=1, dtype=np.float32
        ).tocsr()
        W.data = rng.uniform(-0.6, 0.6, W.nnz).astype(np.float32)
        self.W = W
        self.idx_to_group = {i: f"g{i % self.N_GROUPS}" for i in range(self.N)}
        groups = sorted(set(self.idx_to_group.values()))
        self.node_slopes = {g: float(rng.uniform(0.5, 2)) for g in groups}
        self.pair_slopes = {
            (a, b): float(rng.uniform(0.5, 2))
            for a, b in itertools.product(groups, groups)
            if rng.random() < 0.6
        }
        self.inputs = torch.tensor(
            rng.uniform(0, 1, (self.BATCH, self.N_SENSORY, self.LAYERS)),
            dtype=torch.float32,
        )

    def _model(self, cls, pair, mode, divnorm=False):
        kwargs = dict(
            num_layers=self.LAYERS,
            idx_to_group=self.idx_to_group,
            slope_dict=self.pair_slopes if pair else self.node_slopes,
            bias_dict={g: 0.05 for g in self.node_slopes},
            tau_dict={g: 2.0 for g in self.node_slopes},
            sensory_input_mode=mode,
            device=DEVICE,
        )
        if divnorm:
            kwargs["divisive_normalization"] = {"g1": ["g2", "g3"]}
            W = self.W.copy()
            # divisive connections must be inhibitory
            for r, c in zip(*W.nonzero()):
                if self.idx_to_group[c] == "g1":
                    W[r, c] = -abs(W[r, c])
        else:
            W = self.W
        model = cls(W, list(range(self.N_SENSORY)), **kwargs).to(DEVICE)
        model.set_param_grads(slopes=True, raw_biases=True, tau=True)
        return model

    def _run(self, model, ckpt):
        model.zero_grad()
        x = self.inputs.clone().requires_grad_(True)
        out = model(x, checkpoint_steps=ckpt)
        # weight every entry differently so all gradient components are exercised
        w = torch.linspace(0.5, 1.5, out.numel()).view_as(out)
        (out * w).sum().backward()
        grads = {
            n: p.grad.detach().clone()
            for n, p in model.named_parameters()
            if p.grad is not None
        }
        return out.detach(), x.grad.detach().clone(), grads

    def _compare(self, cls, pair, mode, ckpt, divnorm=False):
        fast = self._model(cls, pair, mode, divnorm)
        ref = self._model(cls, pair, mode, divnorm)
        _use_torch_sparse_mm(ref)
        out_f, xg_f, g_f = self._run(fast, ckpt)
        out_r, xg_r, g_r = self._run(ref, ckpt)
        torch.testing.assert_close(out_f, out_r, rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(xg_f, xg_r, rtol=1e-4, atol=1e-6)
        self.assertEqual(set(g_f), set(g_r))
        self.assertIn("slope", g_f)
        self.assertIn("tau_param", g_f)
        for name in g_r:
            torch.testing.assert_close(
                g_f[name], g_r[name], rtol=1e-4, atol=1e-6, msg=name
            )
        # gradients must not be trivially zero
        self.assertGreater(g_f["slope"].abs().sum().item(), 0)

    def test_multilayered_all_configurations(self):
        for pair, mode, ckpt in itertools.product(
            (False, True), ("add", "replace"), (0, 3)
        ):
            with self.subTest(pair=pair, mode=mode, ckpt=ckpt):
                self._compare(MultilayeredNetwork, pair, mode, ckpt)

    def test_linear_all_configurations(self):
        for pair, mode, ckpt in itertools.product(
            (False, True), ("add", "replace"), (0, 3)
        ):
            with self.subTest(pair=pair, mode=mode, ckpt=ckpt):
                self._compare(LinearNetwork, pair, mode, ckpt)

    def test_with_divisive_normalization(self):
        for pair, ckpt in itertools.product((False, True), (0, 3)):
            with self.subTest(pair=pair, ckpt=ckpt):
                self._compare(MultilayeredNetwork, pair, "add", ckpt, divnorm=True)

    def test_return_layer_list(self):
        for pair in (False, True):
            fast = self._model(MultilayeredNetwork, pair, "add")
            ref = self._model(MultilayeredNetwork, pair, "add")
            _use_torch_sparse_mm(ref)
            grads = []
            for model in (fast, ref):
                layers = model(self.inputs, return_layer_list=True)
                grads.append(
                    torch.autograd.grad(layers[-1].sum(), model.slope)[0]
                )
            torch.testing.assert_close(grads[0], grads[1], rtol=1e-4, atol=1e-6)

    def test_transpose_cache_follows_device_and_replacement(self):
        model = self._model(MultilayeredNetwork, False, "add")
        first = model._transpose_structure()
        self.assertIs(model._transpose_structure()[2], first[2])
        model.all_weights = model.all_weights.cpu().coalesce()
        second = model._transpose_structure()
        self.assertEqual(second[2].device.type, "cpu")


class TestSparseMatmulSpeed(unittest.TestCase):
    @unittest.skipUnless(torch.cuda.is_available(), "timing check needs CUDA")
    def test_backward_faster_than_torch_sparse_mm(self):
        n, nnz, batch = 50_000, 3_000_000, 8
        g = torch.Generator(device="cuda").manual_seed(0)
        idx = torch.randint(0, n, (2, nnz), device="cuda", generator=g)
        val = torch.randn(nnz, device="cuda", generator=g)
        W = torch.sparse_coo_tensor(idx, val, (n, n)).coalesce()
        Wt = W.t().coalesce().to_sparse_csr()
        rows, cols = W._indices()
        x = torch.randn(n, batch, device="cuda", requires_grad=True)

        def backward_time(f, reps=10):
            for _ in range(2):  # warm-up
                f(x).sum().backward()
            torch.cuda.synchronize()
            total = 0.0
            for _ in range(reps):
                y = f(x)
                torch.cuda.synchronize()
                t = time.perf_counter()
                y.backward(torch.ones_like(y))
                torch.cuda.synchronize()
                total += time.perf_counter() - t
            return total / reps

        t_ref = backward_time(lambda v: torch.sparse.mm(W, v))
        t_new = backward_time(
            lambda v: _SparseMatmulCachedTranspose.apply(
                W._values(), v, W, Wt, rows, cols
            )
        )
        print(
            f"\nbackward: torch.sparse.mm {t_ref * 1e3:.2f} ms, "
            f"cached transpose {t_new * 1e3:.2f} ms ({t_ref / t_new:.1f}x)"
        )
        self.assertLess(t_new, t_ref)


if __name__ == "__main__":
    unittest.main()
