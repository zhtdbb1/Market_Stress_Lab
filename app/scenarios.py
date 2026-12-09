"""Scenario engines and pathwise portfolio accounting."""
import numpy as np
from .model import ASSETS, HORIZON, generate

METHODS = ("cvae", "cvae_raw", "historical", "gaussian")


class ScenarioEngine:
    """Fit per-regime Gaussian baselines to the same paths used by the VAE."""

    def __init__(self, artifacts):
        self.weights, paths, labels = artifacts
        self.paths = [paths[labels == i].astype(float) for i in range(3)]
        self.gaussians = []
        self.calibration = []
        for regime, group in enumerate(self.paths):
            # Match same-day sector dependence. Time dependence is intentionally
            # absent in this conventional daily Gaussian comparison.
            daily = group.reshape(-1, len(ASSETS))
            target_mean, target_cov = daily.mean(axis=0), np.cov(daily, rowvar=False)
            self.gaussians.append((target_mean, target_cov))
            simulated = generate(self.weights, regime, 2000, np.random.default_rng(811))
            simulated = simulated.reshape(-1, len(ASSETS))
            source_chol = np.linalg.cholesky(np.cov(simulated, rowvar=False))
            target_chol = np.linalg.cholesky(target_cov)
            transform = np.linalg.solve(source_chol.T, target_chol.T)
            self.calibration.append((simulated.mean(axis=0), target_mean, transform))

    def sample(self, method, regime, count, seed):
        """Return seeded decimal simple returns of shape (count,63,12)."""
        rng = np.random.default_rng(seed)
        if method in ("cvae", "cvae_raw"):
            logs = generate(self.weights, regime, count, rng)
            if method == "cvae":
                source_mean, target_mean, transform = self.calibration[regime]
                logs = (logs - source_mean) @ transform + target_mean
        elif method == "historical":
            pool = self.paths[regime]
            logs = pool[rng.integers(0, len(pool), count)]
        elif method == "gaussian":
            mean, covariance = self.gaussians[regime]
            logs = rng.multivariate_normal(mean, covariance, size=(count, HORIZON))
        else:
            raise ValueError(f"Unknown scenario method {method!r}")
        return np.expm1(logs)


def portfolio_paths(asset_returns, weights):
    """Return daily-rebalanced wealth, exact terminal contributions and drawdown."""
    allocation = np.asarray(weights)
    daily_contributions = asset_returns * allocation
    wealth = np.cumprod(1 + daily_contributions.sum(axis=2), axis=1)
    start = np.ones((len(wealth), 1))
    wealth_with_start = np.concatenate((start, wealth), axis=1)
    terminal_contribution = (wealth_with_start[:, :-1, None] * daily_contributions).sum(axis=1)
    peak = np.maximum.accumulate(wealth_with_start, axis=1)
    drawdown = np.max(1 - wealth_with_start / peak, axis=1)
    return wealth_with_start, terminal_contribution, drawdown


def summarize(asset_returns, weights):
    """Return risk statistics, loss-path attribution, and the wealth quantile fan."""
    wealth, contributions, drawdowns = portfolio_paths(asset_returns, weights)
    terminal = wealth[:, -1] - 1
    # Select a fixed fraction, breaking ties by original sample order.
    count = max(1, int(np.ceil(.05 * len(terminal))))
    tail = np.argsort(terminal, kind="stable")[:count]
    stats = {
        "mean_return": float(terminal.mean()),
        "p05_return": float(np.quantile(terminal, .05)),
        "median_return": float(np.median(terminal)),
        "p95_return": float(np.quantile(terminal, .95)),
        "worst_5pct_mean_return": float(terminal[tail].mean()),
        "loss_probability": float(np.mean(terminal < 0)),
        "median_max_drawdown": float(np.median(drawdowns)),
    }
    return stats, contributions[tail].mean(axis=0), np.quantile(wealth, [.05, .5, .95], axis=0)
