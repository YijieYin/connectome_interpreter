"""train_model's target_node_groups reduction (one gather + per-group sums) must
match a per-group ``outputs[:, members, :].mean(dim=1)`` reduction, and be
faster in the backward."""

import itertools
import time
import unittest

import numpy as np
import pandas as pd
import torch
from scipy.sparse import coo_matrix, random as sparse_random

from connectome_interpreter.activation_maximisation import (
    LinearNetwork,
    MultilayeredNetwork,
    train_model,
)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _per_group_means(groups):
    """Reference reduction: one index + mean per group, stacked."""
    members = [torch.tensor(m) for m in groups.values()]
    return lambda out: torch.stack(
        [out[:, m.to(out.device), :].mean(dim=1) for m in members], dim=1
    )


class TestGroupTargetsMatchPerGroupMean(unittest.TestCase):
    N, BATCH, LAYERS = 12, 6, 4
    # overlapping groups, a duplicate member, a single-member group, str keys
    GROUPS = {"a": [2, 3, 4], "b": [3, 4, 5], "c": [5], "d": [2, 2, 6, 11]}

    def setUp(self):
        W = sparse_random(self.N, self.N, density=0.4, random_state=0).tocsr()
        W.data = (W.data * 0.4).astype(np.float32)
        self.W = W
        self.idx_to_group = {i: f"t{i % 4}" for i in range(self.N)}
        self.inputs = torch.rand(
            self.BATCH, 2, self.LAYERS, generator=torch.Generator().manual_seed(0)
        )
        rng = np.random.default_rng(0)
        rows = [
            {
                "batch": b,
                "neuron_idx": g,
                "layer": int(rng.integers(self.LAYERS)),
                "value": float(rng.uniform(0.1, 0.9)),
            }
            for b in range(self.BATCH)
            for g in self.GROUPS
        ]
        self.targets = pd.DataFrame(rows)

    def _model(self, cls):
        return cls(
            self.W,
            [0, 1],
            num_layers=self.LAYERS,
            idx_to_group=self.idx_to_group,
            device=DEVICE,
        ).to(DEVICE)

    def _train(self, cls, targets, output_transform, train_fraction, groups):
        model = self._model(cls)
        _, history, *_ = train_model(
            model,
            self.inputs,
            targets,
            num_epochs=4,
            wandb=False,
            train_fraction=train_fraction,
            checkpoint_steps=0,
            target_node_groups=groups,
            output_transform=output_transform,
        )
        grads = {
            n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None
        }
        params = {n: p.detach().clone() for n, p in model.named_parameters()}
        return history, grads, params

    def _compare(self, cls, with_layer, transform, train_fraction):
        targets = self.targets if with_layer else self.targets.drop(columns="layer")
        fast = self._train(cls, targets, transform, train_fraction, self.GROUPS)

        reduce = _per_group_means(self.GROUPS)
        row = {g: i for i, g in enumerate(self.GROUPS)}
        ref_targets = targets.assign(neuron_idx=targets["neuron_idx"].map(row))
        ref_transform = (
            reduce if transform is None else (lambda out: reduce(transform(out)))
        )
        ref = self._train(cls, ref_targets, ref_transform, train_fraction, None)

        (h_f, g_f, p_f), (h_r, g_r, p_r) = fast, ref
        for key in ("loss", "activation_loss", "param_reg_loss", "val_loss"):
            np.testing.assert_allclose(h_f[key], h_r[key], rtol=1e-5, atol=1e-7)
        self.assertEqual(set(g_f), set(g_r))
        self.assertTrue(g_f)
        for name in g_r:
            torch.testing.assert_close(g_f[name], g_r[name], rtol=1e-4, atol=1e-7)
        for name in p_r:
            torch.testing.assert_close(p_f[name], p_r[name], rtol=1e-5, atol=1e-7)

    def test_matches_per_group_mean(self):
        for cls, with_layer, transform, frac in itertools.product(
            (MultilayeredNetwork, LinearNetwork),
            (True, False),
            (None, lambda out: out**2 + 0.1 * out),
            (1.0, 0.67),
        ):
            with self.subTest(
                cls=cls.__name__,
                layer=with_layer,
                transform=transform is not None,
                train_fraction=frac,
            ):
                self._compare(cls, with_layer, transform, frac)


class TestGroupTargetsSpeed(unittest.TestCase):
    def test_faster_than_per_group_mean(self):
        """Large output (as returned by forward, on the CPU), 25 small groups:
        the training step must be faster than per-group indexing."""
        n, layers, batch = 60_000, 30, 8
        rng = np.random.default_rng(0)
        nnz = 70_000
        W = coo_matrix(
            (
                rng.uniform(0, 0.1, nnz).astype(np.float32),
                (rng.integers(0, n, nnz), rng.integers(0, n, nnz)),
            ),
            shape=(n, n),
        ).tocsr()
        model = MultilayeredNetwork(
            W,
            list(range(50)),
            num_layers=layers,
            idx_to_group={i: f"t{i % 10}" for i in range(n)},
            device=DEVICE,
        )
        groups = {
            g: rng.choice(
                np.arange(50, n), int(rng.integers(2, 21)), replace=False
            ).tolist()
            for g in range(25)
        }
        targets = pd.DataFrame(
            [
                {"batch": b, "neuron_idx": g, "value": 0.3}
                for b in range(batch)
                for g in groups
            ]
        )
        inputs = torch.rand(batch, 50, layers)

        def run(targets, groups, transform):
            t = time.perf_counter()
            train_model(
                model,
                inputs,
                targets,
                num_epochs=3,
                wandb=False,
                train_fraction=1.0,
                checkpoint_steps=0,
                target_node_groups=groups,
                output_transform=transform,
            )
            return time.perf_counter() - t

        run(targets, groups, None)  # warm-up
        t_new = run(targets, groups, None)
        t_ref = run(targets, None, _per_group_means(groups))
        print(f"\n3 epochs: per-group mean {t_ref:.2f} s, single gather {t_new:.2f} s")
        self.assertLess(t_new, t_ref)


if __name__ == "__main__":
    unittest.main()
