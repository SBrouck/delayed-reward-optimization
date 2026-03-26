from __future__ import annotations

import math
from dataclasses import dataclass
from random import Random


def _dot(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def _mat_vec(A: list[list[float]], x: list[float]) -> list[float]:
    return [_dot(row, x) for row in A]


def _identity(n: int, scale: float) -> list[list[float]]:
    return [[scale if i == j else 0.0 for j in range(n)] for i in range(n)]


def _invert_spd(A: list[list[float]]) -> list[list[float]]:
    """
    Small, auditable SPD matrix inverse (Gauss-Jordan).
    d is small here (<= ~20), so this is fine for the MVP.
    """
    n = len(A)
    # Augment with identity
    M = [row[:] + eye for row, eye in zip(A, _identity(n, 1.0))]
    # Gauss-Jordan
    for i in range(n):
        piv = M[i][i]
        if abs(piv) < 1e-12:
            raise RuntimeError("Singular matrix in LinTS inverse.")
        inv_piv = 1.0 / piv
        for j in range(2 * n):
            M[i][j] *= inv_piv
        for k in range(n):
            if k == i:
                continue
            factor = M[k][i]
            if factor == 0:
                continue
            for j in range(2 * n):
                M[k][j] -= factor * M[i][j]
    return [row[n:] for row in M]


def _chol_sample(rng: Random, mean: list[float], cov: list[list[float]]) -> list[float]:
    """
    Sample from N(mean, cov) using a simple Cholesky for small dims.
    """
    n = len(mean)
    # Cholesky decomposition (lower triangular)
    L = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1):
            s = sum(L[i][k] * L[j][k] for k in range(j))
            if i == j:
                val = cov[i][i] - s
                L[i][j] = math.sqrt(max(val, 1e-12))
            else:
                L[i][j] = (cov[i][j] - s) / max(L[j][j], 1e-12)

    z = [rng.gauss(0.0, 1.0) for _ in range(n)]
    # mean + L z
    out = mean[:]
    for i in range(n):
        out[i] += sum(L[i][j] * z[j] for j in range(i + 1))
    return out


@dataclass
class LinearThompsonSampler:
    """
    LinTS with Bayesian linear regression (Gaussian prior / likelihood).

    We maintain:
      A = lambda * I + sum(phi phi^T)
      b = sum(phi * y)
    Posterior mean: mu = A^{-1} b
    Posterior cov:  sigma^2 * A^{-1}
    """

    dim: int
    lam: float = 1.0
    sigma: float = 0.5
    _A: list[list[float]] | None = None
    _b: list[float] | None = None
    _rng: Random | None = None

    def reset(self, seed: int) -> None:
        self._A = _identity(self.dim, self.lam)
        self._b = [0.0] * self.dim
        self._rng = Random(seed)

    def update(self, phi: list[float], y: float) -> None:
        if self._A is None or self._b is None:
            raise RuntimeError("Call reset(seed) before update().")
        for i in range(self.dim):
            self._b[i] += phi[i] * y
            row_i = self._A[i]
            pi = phi[i]
            for j in range(self.dim):
                row_i[j] += pi * phi[j]

    def sample_theta(self) -> list[float]:
        if self._A is None or self._b is None or self._rng is None:
            raise RuntimeError("Call reset(seed) before sample_theta().")
        Ainv = _invert_spd(self._A)
        mu = _mat_vec(Ainv, self._b)
        cov = [[self.sigma * self.sigma * v for v in row] for row in Ainv]
        return _chol_sample(self._rng, mu, cov)

