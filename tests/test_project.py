"""Regression checks for the hand-derived VAE gradient and accounting identity."""
import unittest
from pathlib import Path
import numpy as np
from app.model import ASSETS, DIM, LATENT_DIM, load_artifacts, objective
from app.scenarios import ScenarioEngine, portfolio_paths, summarize

ROOT = Path(__file__).resolve().parents[1]


class StressLabTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.artifacts = load_artifacts(ROOT/"data")
        cls.engine = ScenarioEngine(cls.artifacts)

    def test_manual_gradient_matches_finite_difference(self):
        original, _, _ = self.artifacts
        weights = {k: v.astype(float) for k,v in original.items()}
        rng = np.random.default_rng(7)
        x = rng.standard_normal((3,DIM))
        condition = np.eye(3)
        noise = rng.standard_normal((3,LATENT_DIM))
        _, grad = objective(weights,x,condition,noise,True)
        for name in grad:
            idx = np.unravel_index(np.argmax(np.abs(grad[name])),grad[name].shape)
            w = weights[name]
            original_value = w[idx]
            w[idx] = original_value+1e-5
            above = objective(weights,x,condition,noise)
            w[idx] = original_value-1e-5
            below = objective(weights,x,condition,noise)
            w[idx] = original_value
            self.assertAlmostEqual((above-below)/2e-5,grad[name][idx],places=7)

    def test_seed_and_portfolio_accounting(self):
        paths = self.engine.sample("cvae",2,100,123)
        np.testing.assert_array_equal(paths,self.engine.sample("cvae",2,100,123))
        self.assertTrue(np.isfinite(paths).all() and np.all(paths > -1))
        weights = np.ones(len(ASSETS))/len(ASSETS)
        wealth, contributions, drawdown = portfolio_paths(paths, weights)
        np.testing.assert_allclose(contributions.sum(axis=1),wealth[:,-1]-1,atol=1e-12)
        self.assertTrue(np.all(drawdown >= 0))
        summary, tail, fan = summarize(paths,weights)
        self.assertAlmostEqual(tail.sum(),summary["worst_5pct_mean_return"])
        self.assertEqual(fan.shape,(3,64))
