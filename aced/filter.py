"""Sequential Bayesian tracker of the link's Bell-diagonal state.

Particles live in additive-log-ratio coordinates y = log(q[1:] / q[0]) so that a
Gaussian random walk keeps them on the simplex.  The gauge q[0] > 1/2 (the
link is entangled and |Phi+> is the reference) removes the s <-> 1-s ambiguity
of herald statistics (see Disti-Mator, Commun. Phys. 2025).

Three kinds of evidence are supported, all with exact likelihoods that include
the local gate / readout noise:

* heralds   - success counts of each round of a *productive* recurrence
              protocol (the ACED data source: free, no pairs sacrificed)
* probes    - dedicated one-round distillation tests in chosen frames whose
              outputs are discarded (open-loop "distimation")
* tomography- sacrificed pairs measured in X(x)X, Y(x)Y or Z(x)Z
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np

from .bell import LocalNoise, distill_round, qber


def _to_q(y):
    z = np.concatenate([np.zeros(y.shape[:-1] + (1,)), y], axis=-1)
    z -= z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def _to_y(q):
    q = np.clip(q, 1e-12, 1)
    return np.log(q[..., 1:] / q[..., :1])


def _binom_loglik(p, n, s):
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return s * np.log(p) + (n - s) * np.log1p(-p)


class ParticleFilter:
    """Particle filter with a self-tuning drift rate.

    Each particle carries its own random-walk step size (log-uniform prior on
    [step_min, step_max]); particles whose step matches the true drift explain
    the heralds best and are selected by resampling, so the filter adapts its
    memory length online (slow drift -> long memory, jumps -> short memory).
    Pass ``step`` to fix a single step size instead.

    With ``device_range = r`` the filter is also *self-calibrating*: every
    particle carries multiplicative factors for the device's CNOT error p2 and
    readout error pm (log-uniform prior on [1/r, r] x nominal).  Heralds of
    different depths/frames constrain link and device noise differently, and
    whatever stays unresolved is integrated over by the planner, so the risk
    constraint also covers device miscalibration.
    """

    def __init__(self, noise: LocalNoise, n_particles: int = 1000, step: float | None = None,
                 rejuvenate: float = 0.01, rng=None, f_min: float = 0.5,
                 step_min: float = 0.005, step_max: float = 0.4, step_jitter: float = 0.05,
                 device_range: float | None = None, device_step: float = 0.003,
                 temper: float = 1.0, device_floor: bool = False, frame_dev_max: float = 0.0):
        self.noise = noise
        self.temper = temper      # power-posterior exponent (1 = exact Bayes)
        self.K = n_particles
        self.rejuvenate = rejuvenate
        self.f_min = f_min
        self.rng = rng if rng is not None else np.random.default_rng()
        self.step_bounds = (np.log(step_min), np.log(step_max))
        self.step_jitter = 0.0 if step is not None else step_jitter
        self.y = _to_y(self._prior(self.K))
        self.logs = (np.full(self.K, np.log(step)) if step is not None
                     else self._prior_logs(self.K))
        self.logw = np.zeros(self.K)
        self.device_range = device_range
        self.device_step = device_step
        # device_floor: the device cannot be better than its calibration (factors in [1, r])
        self.device_floor = device_floor
        # frame_dev_max > 0: three extra per-particle parameters, the additional depolarization
        # after the frame rotation for frames with undetected error X, Z, Y (frame-wise beta_f)
        self.frame_dev_max = frame_dev_max
        self.dev = self._prior_dev(self.K) if device_range else None

    def _dev_bounds(self):
        lr = np.log(self.device_range)
        lo = np.array([0.0 if self.device_floor else -lr] * 2 + [0.0] * (3 if self.frame_dev_max else 0))
        hi = np.array([lr] * 2 + [self.frame_dev_max] * (3 if self.frame_dev_max else 0))
        return lo, hi

    def _prior_dev(self, k):
        lo, hi = self._dev_bounds()
        return self.rng.uniform(lo, hi, size=(k, len(lo)))

    def _clip_dev(self, d):
        lo, hi = self._dev_bounds()
        return np.clip(d, lo, hi)

    def particle_noise(self, idx=None):
        """LocalNoise for all particles (or a subset); scalar if not self-calibrating."""
        if self.dev is None:
            return self.noise
        d = self.dev if idx is None else self.dev[idx]
        n = self.noise
        extra = {}
        if self.frame_dev_max:
            base = n.p1_frame if len(n.p1_frame) else (0.0, 0.0, 0.0)
            extra["p1_frame"] = tuple(base[k] + d[:, 2 + k] for k in range(3))
        return replace(n, p2=n.p2 * np.exp(d[:, 0]), pm=np.clip(n.pm * np.exp(d[:, 1]), 0, 0.5),
                       pglob=np.clip(n.pglob * np.exp(d[:, 0]), 0, 1), **extra)

    def _prior_logs(self, k):
        return self.rng.uniform(*self.step_bounds, size=k)

    # ------------------------------------------------------------------ prior
    def _prior(self, k):
        """Broad prior: F ~ U(f_min, 0.99), errors ~ (1-F) Dirichlet(1,1,1)."""
        F = self.rng.uniform(self.f_min + 0.01, 0.99, size=k)
        e = self.rng.dirichlet(np.ones(3), size=k) * (1 - F)[:, None]
        return np.concatenate([F[:, None], e], axis=1)

    # ------------------------------------------------------------- accessors
    @property
    def q(self):
        return _to_q(self.y)

    @property
    def w(self):
        w = np.exp(self.logw - self.logw.max())
        return w / w.sum()

    def mean(self):
        return self.w @ self.q

    def ess(self):
        w = self.w
        return 1.0 / np.sum(w**2)

    def sample(self, m, rng=None):
        return self.sample_with_noise(m, rng)[0]

    def sample_with_noise(self, m, rng=None):
        rng = rng or self.rng
        idx = rng.choice(self.K, size=m, p=self.w)
        return self.q[idx], self.particle_noise(idx)

    def device_estimate(self):
        """Posterior mean of the (p2, pm) calibration factors (and frame terms), or None."""
        if self.dev is None:
            return None
        m = self.w @ self.dev
        return np.concatenate([np.exp(m[:2]), m[2:]])

    # -------------------------------------------------------------- dynamics
    def predict(self):
        if self.step_jitter:
            self.logs = np.clip(self.logs + self.step_jitter * self.rng.normal(size=self.K),
                                *self.step_bounds)
        if self.dev is not None and self.device_step:
            step = np.full(self.dev.shape[1], self.device_step)
            step[2:] = self.device_step * self.frame_dev_max      # same relative diffusion
            self.dev = self._clip_dev(self.dev + step * self.rng.normal(size=self.dev.shape))
        y_new = self.y + np.exp(self.logs)[:, None] * self.rng.normal(size=self.y.shape)
        ok = _to_q(y_new)[:, 0] > self.f_min
        self.y = np.where(ok[:, None], y_new, self.y)
        if self.rejuvenate > 0:
            m = self.rng.random(self.K) < self.rejuvenate
            if m.any():
                self.y[m] = _to_y(self._prior(int(m.sum())))
                if self.step_jitter:
                    self.logs[m] = self._prior_logs(int(m.sum()))
                if self.dev is not None:
                    self.dev[m] = self._prior_dev(int(m.sum()))
                # rejuvenated particles inherit the median weight so they can win
                self.logw[m] = np.median(self.logw)

    def step_estimate(self):
        return float(np.exp(self.w @ self.logs))

    # ------------------------------------------------------------ evidence
    def _heralds_loglik(self, frames, twirl, counts):
        """counts: list of (n_r, s_r) for rounds r = 1..R."""
        q = self.q
        ll = np.zeros(self.K)
        for r, (f, (n, s)) in enumerate(zip(frames, counts)):
            if n == 0:
                break
            q, p = distill_round(q, f, self.particle_noise(), twirl, level=r)
            ll += _binom_loglik(p, n, s)
        return ll

    def update_heralds(self, frames, twirl, counts):
        self.logw += self.temper * self._heralds_loglik(frames, twirl, counts)
        self._maybe_resample()

    def update_herald_groups(self, groups):
        """Heralds from pairs with arbitrary histories (discrete-event setting).

        groups: list of (frames, twirl, n, s) where ``frames`` is the full frame
        history of the pairs *including* the round being heralded; both input
        pairs share that history.  Only the last round's herald is scored.
        """
        if not groups:
            return
        q0 = self.q
        nz = self.particle_noise()
        ll = np.zeros(self.K)
        cache = {}
        for frames, twirl, n, s in groups:
            if n == 0:
                continue
            hist = tuple(frames[:-1])
            if (hist, twirl) not in cache:
                q = q0
                for r, f in enumerate(hist):
                    q, _ = distill_round(q, f, nz, twirl, level=r)
                cache[(hist, twirl)] = q
            _, p = distill_round(cache[(hist, twirl)], frames[-1], nz, twirl, level=len(hist))
            ll += _binom_loglik(p, n, s)
        self.logw += self.temper * ll
        self._maybe_resample()

    def update_probes(self, probe_counts):
        """probe_counts: list of (frame, n, s) for one-round tests."""
        q = self.q
        ll = np.zeros(self.K)
        for f, n, s in probe_counts:
            if n == 0:
                continue
            _, p = distill_round(q, f, self.particle_noise(), level=0)
            ll += _binom_loglik(p, n, s)
        self.logw += self.temper * ll
        self._maybe_resample()

    def update_tomography(self, tomo_counts):
        """tomo_counts: dict basis -> (n, k_errors) with basis in 'ZXY'."""
        eZ, eX, eY = qber(self.q)
        pm = np.asarray(self.particle_noise().pm)
        m = 2 * pm * (1 - pm)
        e = {"Z": eZ, "X": eX, "Y": eY}
        ll = np.zeros(self.K)
        for b, (n, k) in tomo_counts.items():
            if n == 0:
                continue
            p = e[b] * (1 - m) + (1 - e[b]) * m
            ll += _binom_loglik(p, n, k)
        self.logw += self.temper * ll
        self._maybe_resample()

    # ------------------------------------------------------------ resampling
    def _maybe_resample(self):
        if self.ess() < self.K / 2:
            w = self.w
            u = (self.rng.random() + np.arange(self.K)) / self.K
            idx = np.searchsorted(np.cumsum(w), u)
            idx = np.minimum(idx, self.K - 1)
            self.y = self.y[idx]
            self.logs = self.logs[idx]
            if self.dev is not None:
                self.dev = self.dev[idx]
                sd = np.std(self.dev, axis=0, keepdims=True)
                self.dev = self._clip_dev(self.dev + 0.2 * sd * self.rng.normal(size=self.dev.shape))
            # regularisation jitter (kernel density) proportional to spread
            spread = np.std(self.y, axis=0, keepdims=True)
            jit = 0.2 * spread * self.rng.normal(size=self.y.shape)
            y_new = self.y + jit
            ok = _to_q(y_new)[:, 0] > self.f_min
            self.y = np.where(ok[:, None], y_new, self.y)
            self.logw = np.zeros(self.K)
