"""Numerical checks of every closed-form statement used in the paper."""
import numpy as np

from aced.bell import (IDX, LocalNoise, N_FRAMES, apply_frame, distill_round, undetected_error)
from aced.theory import (breakeven_undetected_error, fisher_information, herald_bias, herald_curve, ideal_round,
                         invert_heralds, partner_frame, round_with_readout, slot_asymmetry, tracking_rmse)


def _isclose(a, b, atol=1e-12):
    return np.isclose(a, b, rtol=0, atol=atol)


def _allclose(a, b, atol=1e-12):
    return np.allclose(a, b, rtol=0, atol=atol)


def test_ideal_round_formula():
    rng = np.random.default_rng(0)
    for _ in range(20):
        q = rng.dirichlet([10, 1, 1, 1])
        for f in range(N_FRAMES):
            out, p = distill_round(q, f)
            F, P = ideal_round(q[0], q[undetected_error(f)])
            assert _isclose(out[0], F) and _isclose(p, P)


def test_breakeven():
    for F in (0.7, 0.8, 0.9, 0.95):
        e = breakeven_undetected_error(F)
        Fo, _ = ideal_round(F, e)
        assert _isclose(Fo, F, atol=1e-9)
        assert ideal_round(F, e * 0.9)[0] > F and ideal_round(F, min(e * 1.1, 1 - F))[0] < F


def test_lemma1_readout_closed_form_and_asymmetry():
    rng = np.random.default_rng(1)
    for _ in range(30):
        q = rng.dirichlet([10, 1, 2, 1.5])
        pm = rng.uniform(0, 0.05)
        m = 2 * pm * (1 - pm)
        for f in range(N_FRAMES):
            rot, P = round_with_readout(q, f, m)
            out, p = distill_round(q, f, LocalNoise(pm=pm))
            assert _isclose(P, p)
            assert _allclose(apply_frame(out, f), rot / P)
            g = partner_frame(f)
            dF = distill_round(q, f, LocalNoise(pm=pm))[0][0] - distill_round(q, g, LocalNoise(pm=pm))[0][0]
            assert _isclose(dF, slot_asymmetry(q, f, m), atol=1e-12)


def test_no_asymmetry_without_readout_error():
    rng = np.random.default_rng(2)
    noise = LocalNoise(p1=1e-3, p2=2e-2, pglob=0.01)       # gate noise alone keeps the symmetry
    for _ in range(20):
        q = rng.dirichlet([10, 1, 2, 1.5])
        for f in range(N_FRAMES):
            a = distill_round(q, f, noise)
            b = distill_round(q, partner_frame(f), noise)
            assert _isclose(a[0][0], b[0][0]) and _isclose(a[1], b[1])


def test_prop2_herald_depends_only_on_x_u():
    noise = LocalNoise(p1=2e-3, p2=1.5e-2, pm=1e-2, pglob=0.01)
    rng = np.random.default_rng(3)
    for _ in range(40):
        q = rng.dirichlet([12, 1, 1, 1])
        for f in range(N_FRAMES):
            u = undetected_error(f)
            _, p = distill_round(q, f, noise)
            assert _isclose(p, herald_curve(q[0] + q[u], noise), atol=1e-12)


def test_prop2_inversion_recovers_state():
    noise = LocalNoise(p1=1e-3, p2=1e-2, pm=1e-2)
    q = np.array([0.86, 0.03, 0.08, 0.03])
    probs = {}
    for lab in ("X", "Z", "Y"):
        f = next(f for f in range(N_FRAMES) if undetected_error(f) == IDX[lab])
        probs[lab] = float(distill_round(q, f, noise)[1])
    assert _allclose(invert_heralds(probs, noise), q, atol=1e-5)


def test_fisher_positive_above_half():
    noise = LocalNoise(p2=1e-2, pm=1e-2)
    x = np.linspace(0.55, 0.99, 20)
    assert np.all(fisher_information(x, noise) > 0)


def test_prop2_closed_form_bias():
    for nz in (LocalNoise(), LocalNoise(p1=1e-3, p2=1e-2, pm=1e-2, pglob=0.01),
               LocalNoise(p1=5e-3, p2=4e-2, pm=3e-2, pglob=0.05)):
        x = np.linspace(0.5, 1, 11)
        assert _allclose(herald_curve(x, nz), 0.5 + 0.5 * herald_bias(nz) * (2 * x - 1) ** 2, atol=1e-14)


def test_breakeven_asymptote_half_infidelity():
    for eps in (1e-3, 1e-4):
        assert abs(breakeven_undetected_error(1 - eps) / eps - 0.5) < 2 * eps


def test_breakeven_closed_form_sqrtF_minus_F():
    for F in np.linspace(0.51, 0.999, 25):
        assert _isclose(breakeven_undetected_error(F), np.sqrt(F) - F, atol=1e-12)


def test_fisher_closed_form():
    """I(x) = h'(x)^2 / (h (1-h)) with h' = 2 beta (2x - 1)."""
    for nz in (LocalNoise(), LocalNoise(p1=1e-3, p2=1e-2, pm=1e-2, pglob=0.01)):
        x = np.linspace(0.55, 0.99, 15)
        h = herald_curve(x, nz)
        closed = (2 * herald_bias(nz) * (2 * x - 1)) ** 2 / (h * (1 - h))
        assert _allclose(fisher_information(x, nz), closed, atol=1e-6)


def test_tracking_bound_is_fixed_point_of_pcrb_recursion():
    for sigma, n, info in ((0.01, 128, 13.9), (0.003, 32, 5.0), (0.05, 2048, 20.0)):
        J = 1.0
        for _ in range(20000):
            J = 1.0 / (sigma ** 2 + 1.0 / J) + n * info
        V = 1.0 / (n * info)
        closed = 0.5 * sigma ** 2 * (np.sqrt(1 + 4 * V / sigma ** 2) - 1)
        assert _isclose(1.0 / J, closed, atol=1e-15)
        assert _isclose(tracking_rmse(sigma, n, info) ** 2, closed, atol=1e-15)
        assert closed <= sigma * np.sqrt(V)          # asymptote approached from below
