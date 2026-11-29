"""Parametric baseline filter: iterated extended Kalman filter in additive-log-ratio coordinates.

Same state coordinates, likelihood model and planner interface as the particle filter, but the
posterior is a single Gaussian N(m, P) with a fixed random-walk step. Herald counts of all rounds of
an epoch are one vector observation z_r = s_r / n_r with variance h_r (1 - h_r) / n_r, linearized by
finite differences and iterated (Gauss-Newton) to handle the nonlinearity of deeper rounds.
"""
from __future__ import annotations

import numpy as np

from .bell import LocalNoise, distill_round, qber
from .filter import _to_q, _to_y


class GaussianFilter:
    def __init__(self, noise: LocalNoise, step: float = 0.05, rng=None, iters: int = 3, h: float = 1e-4):
        self.noise = noise
        self.step = step
        self.rng = rng if rng is not None else np.random.default_rng()
        self.iters = iters
        self.h = h
        self.m = _to_y(np.array([0.75, 0.25 / 3, 0.25 / 3, 0.25 / 3]))
        self.P = np.eye(3) * 1.5
        self.dev = None

    # ------------------------------------------------------------ interface
    def predict(self):
        self.P = self.P + self.step ** 2 * np.eye(3)

    def mean(self):
        return _to_q(self.m)

    @property
    def q(self):
        return self.mean()[None, :]

    def sample_with_noise(self, m, rng=None):
        rng = rng or self.rng
        L = np.linalg.cholesky(self.P + 1e-12 * np.eye(3))
        y = self.m + rng.normal(size=(m, 3)) @ L.T
        q = _to_q(y)
        q = q[q[:, 0] > 0.5] if (q[:, 0] > 0.5).sum() >= max(8, m // 4) else q
        if q.shape[0] < m:
            q = q[rng.integers(q.shape[0], size=m)]
        return q, self.noise

    def sample(self, m, rng=None):
        return self.sample_with_noise(m, rng)[0]

    def device_estimate(self):
        return None

    # ------------------------------------------------------------- evidence
    def _obs(self, y, model):
        return np.array(model(_to_q(y)))

    def _update(self, z, var, model):
        """Iterated EKF update for observations z = model(y) + noise(var)."""
        m0, P0 = self.m.copy(), self.P.copy()
        m = m0.copy()
        for _ in range(self.iters):
            hx = self._obs(m, model)
            H = np.empty((len(z), 3))
            for k in range(3):
                d = np.zeros(3)
                d[k] = self.h
                H[:, k] = (self._obs(m + d, model) - self._obs(m - d, model)) / (2 * self.h)
            R = np.diag(np.maximum(var(hx), 1e-9))
            S = H @ P0 @ H.T + R
            K = P0 @ H.T @ np.linalg.inv(S)
            m = m0 + K @ (z - hx - H @ (m0 - m))
        self.m = m
        self.P = (np.eye(3) - K @ H) @ P0
        self.P = 0.5 * (self.P + self.P.T)

    def update_heralds(self, frames, twirl, counts):
        rounds = list(zip(frames, counts))
        used = [r for r, (_, (n, _)) in enumerate(rounds) if n > 0]
        if not used:
            return
        z = np.array([rounds[r][1][1] / rounds[r][1][0] for r in used])
        ns = np.array([rounds[r][1][0] for r in used], float)

        def model(q):
            out = []
            for r, (f, _) in enumerate(rounds[: used[-1] + 1]):
                q, p = distill_round(q, f, self.noise, twirl, level=r)
                if r in used:
                    out.append(float(p))
            return out

        self._update(z, lambda h: np.clip(h * (1 - h), 1e-4, None) / ns, model)

    def update_tomography(self, tomo_counts):
        items = [(b, n, k) for b, (n, k) in tomo_counts.items() if n > 0]
        if not items:
            return
        m_ro = 2 * self.noise.pm * (1 - self.noise.pm)
        idx = {"Z": 0, "X": 1, "Y": 2}
        z = np.array([k / n for _, n, k in items])
        ns = np.array([n for _, n, _ in items], float)

        def model(q):
            e = qber(q)
            return [e[idx[b]] * (1 - m_ro) + (1 - e[idx[b]]) * m_ro for b, _, _ in items]

        self._update(z, lambda h: np.clip(h * (1 - h), 1e-4, None) / ns, model)

    def update_probes(self, probe_counts):
        for f, n, s in probe_counts:
            if n:
                self.update_heralds((f,), False, [(n, s)])

    def update_herald_groups(self, groups):
        for frames, twirl, n, s in groups:
            if n:
                self.update_heralds(tuple(frames), twirl, [(0, 0)] * (len(frames) - 1) + [(n, s)])  # history only
