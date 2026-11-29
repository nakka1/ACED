"""Closed-form results used in the paper (each is checked numerically in tests/test_theory.py).

Notation: q = (F, e_X, e_Z, e_Y) Bell-diagonal (ACED order I, X, Z, Y).
For a frame leaving error u undetected, x_u = F + e_u is the weight of the
"parity-even" pair {|Phi+>, error u}; the two detected errors (a, b) occupy
the X and Y slots of the rotated frame.
"""
from __future__ import annotations

import numpy as np

from .bell import IDX, LocalNoise, undetected_error, FRAMES, FRAME_INV


# ---------------------------------------------------------------------------
# 1. One round, ideal operations
# ---------------------------------------------------------------------------
def ideal_round(F, e_u):
    """Fidelity and success probability after one ideal round leaving e_u undetected."""
    P = (F + e_u) ** 2 + (1 - F - e_u) ** 2
    return (F ** 2 + e_u ** 2) / P, P


def breakeven_undetected_error(F):
    """Largest undetected error for which one ideal round does not lower the fidelity.

    Solves F^2 + e^2 = F [ (F+e)^2 + (1-F-e)^2 ] for e in [0, 1-F].  After dividing by
    (1 - 2F) the quadratic is e^2 + 2F e - F(1-F) = 0, i.e. e* = sqrt(F) - F."""
    # (1 - 2F) e^2 + 2F(1-2F) e ... expand: F^2 + e^2 = F[2(F+e)^2 - 2(F+e) + 1]
    # -> (1-2F) e^2 + (-4F^2 + 2F) e + (F^2 - 2F^3 + 2F^2 - F) = 0
    a = 1 - 2 * F
    b = 2 * F - 4 * F ** 2
    c = 3 * F ** 2 - 2 * F ** 3 - F
    disc = b * b - 4 * a * c
    roots = [(-b + s * np.sqrt(disc)) / (2 * a) for s in (1, -1)]
    roots = [r for r in roots if -1e-12 <= r <= 1 - F + 1e-12]
    return float(min(roots)) if roots else np.nan


# ---------------------------------------------------------------------------
# 2. Readout errors break the X/Y-slot symmetry (Lemma 1)
# ---------------------------------------------------------------------------
def slots(q, f):
    """(F, e_u, e_Xslot, e_Yslot) for frame f."""
    inv = FRAME_INV[f]
    return q[0], q[inv[IDX["Z"]]], q[inv[IDX["X"]]], q[inv[IDX["Y"]]]


def round_with_readout(q, f, m):
    """Exact one-round output (unnormalised Bell weights in the *rotated* frame,
    order I, X, Z, Y) and success probability with parity-flip probability m and
    otherwise ideal gates.  Closed form of Lemma 1."""
    I, Z, X, Y = slots(q, f)
    out_I = (1 - m) * (I * I + Z * Z) + m * (I * X + Z * Y)
    out_Z = (1 - m) * 2 * I * Z + m * (I * Y + Z * X)
    out_X = (1 - m) * (X * X + Y * Y) + m * (X * I + Y * Z)
    out_Y = (1 - m) * 2 * X * Y + m * (X * Z + Y * I)
    P = out_I + out_Z + out_X + out_Y
    return np.array([out_I, out_X, out_Z, out_Y]), P


def slot_asymmetry(q, f, m):
    """F(frame f) - F(frame f') where f' leaves the same error undetected but swaps
    the detected errors between the X and Y slots:  m (e_Xslot - e_Yslot)(F - e_u) / P."""
    I, Z, X, Y = slots(q, f)
    _, P = round_with_readout(q, f, m)
    return m * (X - Y) * (I - Z) / P


def partner_frame(f):
    """The other frame leaving the same error undetected."""
    u = undetected_error(f)
    return next(g for g in range(len(FRAMES)) if g != f and undetected_error(g) == u)


# ---------------------------------------------------------------------------
# 3. Heralds depend on q only through x_u (Proposition 2: identifiability)
# ---------------------------------------------------------------------------
def herald_curve(x, noise: LocalNoise):
    """Success probability of a round as a function of x_u for Pauli device noise.

    x -> single-qubit depolarising on the 4 input qubits (after the frame) ->
    parity flips from the two local CNOT depolarisations (8/15 of the Paulis flip
    the measured parity) and from readout -> global failure (success 1/2).
    """
    x = np.asarray(x, dtype=float)
    d = 1 - 4 * noise.p1 / 3
    xt = 0.5 + d * d * (x - 0.5)                # two single-qubit depolarisations per pair
    P = xt ** 2 + (1 - xt) ** 2
    phi2 = 8 * noise.p2 / 15
    m = 2 * noise.pm * (1 - noise.pm)
    flips = [phi2, phi2, m]
    phi = 0.0
    for p in flips:                              # compose independent parity flips
        phi = phi * (1 - p) + (1 - phi) * p
    p = phi + (1 - 2 * phi) * P
    return (1 - noise.pglob) * p + noise.pglob / 2


def herald_bias(noise: LocalNoise):
    """Parity bias beta of the noise-induced herald flip, so that
    P_succ = [1 + beta (2 x_u - 1)^2] / 2  (Proposition 2, local depolarising model)."""
    return ((1 - noise.pglob) * (1 - 4 * noise.p1 / 3) ** 4 * (1 - 16 * noise.p2 / 15) ** 2
            * (1 - 2 * noise.pm) ** 2)


def invert_heralds(p_by_undetected: dict, noise: LocalNoise):
    """Recover q from the three herald probabilities {undetected label: p}."""
    grid = np.linspace(0.5, 1.0, 200001)
    curve = herald_curve(grid, noise)
    x = {u: float(np.interp(p, curve, grid)) for u, p in p_by_undetected.items()}
    F = (sum(x.values()) - 1) / 2
    q = np.zeros(4)
    q[0] = F
    for u, xv in x.items():
        q[IDX[u]] = xv - F
    return q


def fisher_information(x, noise: LocalNoise, h=1e-6):
    """Fisher information about x_u carried by one herald."""
    p = herald_curve(x, noise)
    dp = (herald_curve(x + h, noise) - herald_curve(x - h, noise)) / (2 * h)
    return dp ** 2 / (p * (1 - p))


# ---------------------------------------------------------------------------
# 4. Tracking bound (random-walk drift, Kalman steady state)
# ---------------------------------------------------------------------------
def tracking_rmse(sigma_step, n_heralds, info):
    """Steady-state posterior RMSE of a scalar random walk with per-epoch step
    sigma_step observed through n_heralds Bernoulli heralds of Fisher info `info`.
    For sigma^2 << R: RMSE ~ (sigma^2 R)^(1/4),  R = 1/(n I)."""
    R = 1.0 / (n_heralds * info)
    s2 = sigma_step ** 2
    Pm = 0.5 * s2 * (1 + np.sqrt(1 + 4 * R / s2))   # prior (predicted) variance
    Pp = Pm * R / (Pm + R)                          # posterior variance
    return np.sqrt(Pp)
