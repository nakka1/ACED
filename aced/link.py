"""Link models: raw Bell-diagonal states whose noise drifts in time.

Physical picture: a polarisation-encoded Bell pair where one photon crosses a
fibre.  After (imperfect) active polarisation compensation there is a residual
unitary rotation exp(-i alpha n.sigma/2) whose axis n and angle alpha wander
with temperature / stress.  Random bilateral Pauli twirling turns it into a
Bell-diagonal state.  On top of that: source depolarisation and memory
dephasing.  The *dominant error type* therefore moves between X, Y and Z as the
axis drifts, which is exactly what makes a fixed distillation frame fail.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .bell import depolarizing, dephasing, twirled_rotation, xor_conv


def raw_state(alpha: float, n, lam: float, pz: float) -> np.ndarray:
    q = twirled_rotation(alpha, n)
    q = xor_conv(q, depolarizing(lam))
    q = xor_conv(q, dephasing(pz))
    return q


def _random_unit(rng):
    v = rng.normal(size=3)
    return v / np.linalg.norm(v)


def _rotate_small(n, sigma, rng):
    """Random-walk step of a unit vector on the sphere."""
    v = n + sigma * rng.normal(size=3)
    return v / np.linalg.norm(v)


@dataclass
class Scenario:
    name: str
    kind: str                  # static | drift | jumps | diurnal
    T: int = 400               # epochs
    alpha_mean: float = 0.62   # rad; sin^2(alpha/2) ~ 0.09 residual rotation error
    alpha_sd: float = 0.08
    alpha_tau: float = 50.0    # OU correlation time of alpha (epochs)
    axis_step: float = 0.05    # rad / epoch for 'drift'
    jump_rate: float = 1 / 80  # per epoch for 'jumps'
    period: float = 200.0      # epochs for 'diurnal'
    lam: float = 0.04          # source depolarisation
    pz: float = 0.015          # memory dephasing of the raw pair
    extra: dict = field(default_factory=dict)

    def generate(self, seed: int) -> np.ndarray:
        """Return q_true with shape (T, 4)."""
        return self.generate_physical(seed)[0]

    def generate_physical(self, seed: int):
        """Return (q_true (T, 4), params) where params[t] = dict(alpha, n, lam, pz)
        describes the *untwirled* physical channel behind q_true[t]."""
        rng = np.random.default_rng(seed)
        params = []
        n = _random_unit(rng)
        alpha = self.alpha_mean
        out = np.empty((self.T, 4))
        base_axis = n.copy()
        for t in range(self.T):
            if self.kind == "static":
                pass
            elif self.kind == "drift":
                n = _rotate_small(n, self.axis_step, rng)
                alpha += -(alpha - self.alpha_mean) / self.alpha_tau + \
                    self.alpha_sd * np.sqrt(2 / self.alpha_tau) * rng.normal()
            elif self.kind == "jumps":
                if rng.random() < self.jump_rate:
                    n = _random_unit(rng)
                n = _rotate_small(n, 0.01, rng)
            elif self.kind == "diurnal":
                # axis precesses around a fixed direction (temperature cycle)
                phi = 2 * np.pi * t / self.period
                perp1 = np.cross(base_axis, [0.0, 0.0, 1.0])
                if np.linalg.norm(perp1) < 1e-6:
                    perp1 = np.array([1.0, 0.0, 0.0])
                perp1 /= np.linalg.norm(perp1)
                perp2 = np.cross(base_axis, perp1)
                n = np.cos(phi) * perp1 + np.sin(phi) * perp2 + 0.25 * base_axis
                n = _rotate_small(n / np.linalg.norm(n), 0.02, rng)
                alpha = self.alpha_mean * (1 + 0.25 * np.sin(2 * phi))
            else:
                raise ValueError(self.kind)
            alpha = float(np.clip(alpha, 0.05, 1.2))
            out[t] = raw_state(alpha, n, self.lam, self.pz)
            params.append({"alpha": alpha, "n": np.array(n, dtype=float), "lam": self.lam, "pz": self.pz})
        return out, params


SCENARIOS = {
    "static": Scenario("static", "static"),
    "slow_drift": Scenario("slow_drift", "drift", axis_step=0.03),
    "fast_drift": Scenario("fast_drift", "drift", axis_step=0.10),
    "jumps": Scenario("jumps", "jumps"),
    "diurnal": Scenario("diurnal", "diurnal"),
}


# ---------------------------------------------------------------------------------------------------------
# Realistic PMD regime (the scenarios above are a stress case): equivalent PMD error p = sin^2(alpha/2)
# of 0.0075 on average instead of 0.09, i.e. tau*sigma_omega ~ 0.17, a mean DGD of ~0.5 ps for a 1-nm (FWHM)
# source at 1550 nm (roughly 50-150 km of modern fibre). Same drift dynamics of the PMD axis; the angle's
# spread is scaled in proportion.
# ---------------------------------------------------------------------------------------------------------
from dataclasses import replace as _replace  # noqa: E402

P_REALISTIC = 0.0075
_A_REAL = float(2 * np.arcsin(np.sqrt(P_REALISTIC)))
REALISTIC = {f"{k}_real": _replace(v, name=f"{k}_real", alpha_mean=_A_REAL, alpha_sd=v.alpha_sd * _A_REAL / v.alpha_mean)
             for k, v in SCENARIOS.items()}
ALL_SCENARIOS = {**SCENARIOS, **REALISTIC}
