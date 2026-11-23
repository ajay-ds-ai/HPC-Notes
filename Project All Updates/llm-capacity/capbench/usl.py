"""Universal Scalability Law and the Karp-Flatt metric (course Week 12, Topic 3), applied to load tests.

Gunther's USL (Guerrilla Capacity Planning, 2007) models throughput against load N (here: concurrent users
of a closed-loop test, as in his load-test examples):

    X(N) = lambda * N / (1 + sigma * (N - 1) + kappa * N * (N - 1))

  lambda  throughput of one user (no queueing, no sharing)
  sigma   contention: the share of work that serialises (Amdahl's serial fraction when kappa = 0)
  kappa   coherency: a pairwise cost growing with N^2; any kappa > 0 makes throughput peak at
          N* = sqrt((1 - sigma) / kappa) and then FALL (retrograde scaling)

The Karp-Flatt metric e(N) = (1/S - 1/N) / (1 - 1/N), with S = X(N) / X(1), is the experimentally
determined serial fraction: flat e(N) means a fixed serial bottleneck, rising e(N) means overhead that
grows with N (Karp & Flatt, CACM 1990).

Caveat for serving: with think time and finite answers, a closed-loop test is not a pure parallel
program (low N under-loads the engine because users are thinking). USL is used here as Gunther uses it,
a descriptive capacity model whose parameters say *what kind* of limit the curve shows.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares


def usl(n, lam: float, sigma: float, kappa: float):
    n = np.asarray(n, dtype=float)
    return lam * n / (1 + sigma * (n - 1) + kappa * n * (n - 1))


@dataclass
class USLFit:
    lam: float
    sigma: float
    kappa: float
    mape: float  # median absolute % error of the fit
    n_points: int

    @property
    def n_star(self) -> float:
        """Load of peak throughput; infinite when kappa is (numerically) zero."""
        return math.sqrt((1 - self.sigma) / self.kappa) if self.kappa > 1e-12 and self.sigma < 1 else math.inf

    @property
    def x_max(self) -> float:
        n = self.n_star
        return float(usl(n, self.lam, self.sigma, self.kappa)) if math.isfinite(n) else self.lam / max(self.sigma, 1e-12)


def fit_usl(n, x, lam: float | None = None) -> USLFit:
    """Least squares in relative error, sigma and kappa bounded to [0, 1]. ``lam`` fixes X(1) when it was
    measured (as Gunther recommends); otherwise it is fitted too."""
    n, x = np.asarray(n, dtype=float), np.asarray(x, dtype=float)

    def resid(p):
        lm, s, k = (lam, *p) if lam is not None else p
        return usl(n, lm, s, k) / x - 1

    lam0 = lam if lam is not None else float(x[0] / n[0])
    p0 = [0.05, 1e-4] if lam is not None else [lam0, 0.05, 1e-4]
    lo = [0, 0] if lam is not None else [lam0 * 0.2, 0, 0]
    hi = [1, 1] if lam is not None else [lam0 * 5, 1, 1]
    r = least_squares(resid, p0, bounds=(lo, hi), x_scale="jac")
    lm, s, k = (lam, *r.x) if lam is not None else r.x
    return USLFit(float(lm), float(s), float(k), float(np.median(np.abs(resid(r.x))) * 100), len(n))


def karp_flatt(n, x, x1: float) -> np.ndarray:
    """Experimentally determined serial fraction at each N > 1 (NaN at N = 1)."""
    n, x = np.asarray(n, dtype=float), np.asarray(x, dtype=float)
    s = x / x1
    with np.errstate(divide="ignore", invalid="ignore"):
        e = (1 / s - 1 / n) / (1 - 1 / n)
    return np.where(n > 1, e, np.nan)
