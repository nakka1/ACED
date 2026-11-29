"""Tests for the second revision: compensation, frame-wise device noise, one-sided device prior,
EKF baseline, certification margin, hardware control circuits."""
import numpy as np
import pytest

from aced.bell import LocalNoise, distill_round, twirled_rotation, undetected_error, xor_conv, depolarizing, dephasing
from aced.compensation import (M_axis_dephasing, TomoCompensator, best_rotation, compensation_gain, fidelity,
                               link_M, populations, rot)
from aced.filter import ParticleFilter
from aced.theory import herald_bias

NISQ = LocalNoise(p1=1e-3, p2=1e-2, pm=1e-2)


def _unit(rng):
    v = rng.normal(size=3)
    return v / np.linalg.norm(v)


def test_populations_match_twirled_rotation():
    rng = np.random.default_rng(0)
    for _ in range(20):
        n, a = _unit(rng), rng.uniform(0.05, 1.2)
        q = xor_conv(xor_conv(twirled_rotation(a, n), depolarizing(0.04)), dephasing(0.015))
        assert np.allclose(populations(link_M(a, n, 0.0, n, 0.04, 0.015)), q, atol=1e-12)


def test_pmd_has_rotation_populations_but_no_gain():
    rng = np.random.default_rng(1)
    for _ in range(20):
        n, a = _unit(rng), rng.uniform(0.05, 1.2)
        p = np.sin(a / 2) ** 2
        assert np.allclose(populations(M_axis_dephasing(p, n)), twirled_rotation(a, n), atol=1e-12)
        assert compensation_gain(M_axis_dephasing(p, n)) < 1e-12
        lam = 0.04
        g = compensation_gain((1 - lam) * rot(n, a))
        assert g == pytest.approx((1 - lam) * np.sin(a / 2) ** 2, abs=1e-12)


def test_kabsch_is_optimal_against_random_rotations():
    rng = np.random.default_rng(2)
    M = link_M(0.5, _unit(rng), 0.06, _unit(rng), 0.04, 0.015)
    best = fidelity(best_rotation(M) @ M)
    for _ in range(2000):
        assert fidelity(rot(_unit(rng), rng.uniform(0, np.pi)) @ M) <= best + 1e-12


def test_tomographic_compensator_converges_on_static_rotation():
    rng = np.random.default_rng(3)
    M = link_M(0.62, _unit(rng), 0.0, [0, 0, 1], 0.04, 0.015)
    tc = TomoCompensator(forget=1.0, m_ro=0.02, rng=rng)
    for _ in range(200):
        tc.measure(M, 27)
    assert fidelity(tc.R @ M) > fidelity(best_rotation(M) @ M) - 0.003


def test_frame_dependent_beta():
    pf = (0.003, 0.0, 0.006)
    noise = LocalNoise(p1=1e-3, p2=1e-2, pm=1e-2, p1_frame=pf)
    q = np.array([0.9, 0.03, 0.04, 0.03])
    b0 = herald_bias(NISQ)
    for f in range(6):
        u = undetected_error(f)
        x = q[0] + q[u]
        _, p = distill_round(q, f, noise)
        beta = (2 * p - 1) / (2 * x - 1) ** 2
        assert beta == pytest.approx(b0 * (1 - 4 * pf[u - 1] / 3) ** 4, rel=1e-9)


def test_scaled_keeps_other_fields():
    n = LocalNoise(p1=1e-3, p2=1e-2, pm=1e-2, pair_corr=0.05, p1_frame=(0.001, 0, 0.002)).scaled(2.0)
    assert n.pair_corr == 0.05 and n.p1_frame == (0.001, 0, 0.002) and n.p2 == pytest.approx(0.02)


def test_device_floor_prior():
    pf = ParticleFilter(NISQ, 500, rng=np.random.default_rng(4), device_range=2.5, device_floor=True)
    assert np.all(pf.dev >= 0) and np.all(pf.dev <= np.log(2.5) + 1e-12)
    pf2 = ParticleFilter(NISQ, 500, rng=np.random.default_rng(4), device_range=2.5, frame_dev_max=0.01)
    assert pf2.dev.shape == (500, 5) and np.all(pf2.dev[:, 2:] >= 0) and np.all(pf2.dev[:, 2:] <= 0.01)
    nz = pf2.particle_noise()
    assert len(nz.p1_frame) == 3 and nz.p1_frame[0].shape == (500,)


def test_ekf_tracks_static_state():
    from aced.gaussfilter import GaussianFilter
    rng = np.random.default_rng(5)
    q = np.array([0.87, 0.02, 0.09, 0.02])
    gf = GaussianFilter(NISQ, step=0.02, rng=rng)
    frames = [(0, 1, 2), (2, 1, 0), (1, 0, 2)]
    for t in range(60):
        fr = frames[t % 3]
        qq, n, counts = q, 128, []
        for f in fr:
            qq, p = distill_round(qq, f, NISQ)
            s = int(rng.binomial(n, p))
            counts.append((n, s))
            n = s // 2
        gf.predict()
        gf.update_heralds(fr, False, counts)
    assert 0.5 * np.abs(gf.mean() - q).sum() < 0.03


def test_certification_margin_sign():
    from aced.policies import Policy, PolicyConfig
    pol = Policy(PolicyConfig("c", "adaptive", use_heralds=True, planner="chance", extra={"certify": 0.05}),
                 NISQ, 0.95, np.random.default_rng(6))
    m = 2 * NISQ.pm * (1 - NISQ.pm)
    F_true, F_pred = 0.94, 0.96
    pass_true = (1 + 2 * F_true) / 3
    for _ in range(40):
        n = 30
        k = int(round(n * (pass_true * (1 - m) + (1 - pass_true) * m)))
        pol._certify({"counts": {"Z": (n // 3, k // 3), "X": (n // 3, k // 3), "Y": (n // 3, k // 3)},
                      "F_pred": F_pred})
    assert pol.cert_margin > 0.01


def test_control_circuit_ideal():
    qiskit_aer = pytest.importorskip("qiskit_aer")
    from qiskit import transpile
    from aced.circuits import control_circuit
    sim = qiskit_aer.AerSimulator()
    lab = {"I": 0, "X": 1, "Z": 2, "Y": 3}
    for e1 in "IXZY":
        for e2 in "IXZY":
            cnt = sim.run(transpile(control_circuit(e1, e2), sim), shots=64, seed_simulator=1).result().get_counts()
            for b in cnt:
                b = b.replace(" ", "")
                c0, c1, zb, xb = int(b[-1]), int(b[-2]), int(b[-3]), int(b[-4])
                assert (c0 == c1) == (e2 in "IZ")
                assert (xb | (zb << 1)) == lab[e1]


def test_compensation_gain_on_density_matrix():
    """Kabsch fidelity equals a numerical optimum over local unitaries acting on the density matrix."""
    from scipy.optimize import minimize
    from aced import dmtruth as dm
    rng = np.random.default_rng(7)
    m, n = _unit(rng), _unit(rng)
    I2, X, Y, Z = dm.I2, dm.X, dm.Y, dm.Z

    def U(v):
        a = np.linalg.norm(v)
        k = v / a if a > 0 else np.array([0.0, 0.0, 1.0])
        return np.cos(a / 2) * I2 - 1j * np.sin(a / 2) * (k[0] * X + k[1] * Y + k[2] * Z)

    psi = np.kron(U(0.4 * m), I2) @ dm.PHI_PLUS
    rho = np.outer(psi, psi.conj())
    N = n[0] * X + n[1] * Y + n[2] * Z
    rho = 0.93 * rho + 0.07 * np.kron(N, I2) @ rho @ np.kron(N, I2)
    rho = dm._apply_1q_kraus(rho, dm._depol1_kraus(0.03), 0, 2)
    M = link_M(0.4, m, 0.07, n, 0.04, 0.0)
    assert dm.fidelity(rho) == pytest.approx(fidelity(M), abs=1e-12)

    def neg(v):
        W = np.kron(U(v[:3]), U(v[3:]))
        return -dm.fidelity(W @ rho @ W.conj().T)

    best = max(-minimize(neg, rng.normal(size=6)).fun for _ in range(8))
    assert best == pytest.approx(fidelity(best_rotation(M) @ M), abs=1e-6)


def test_certification_random_bases_unbiased():
    """Certification counts drawn as in sim.py give an unbiased fidelity estimate for an anisotropic state."""
    rng = np.random.default_rng(8)
    q = np.array([0.93, 0.005, 0.06, 0.005])          # Z-dominated: a Z-only estimator would be biased
    from aced.bell import qber
    eZ, eX, eY = qber(q)
    est = []
    for _ in range(4000):
        alloc = rng.multinomial(2, [1 / 3] * 3)
        n = passes = 0
        for e, nb in zip((eZ, eX, eY), alloc):
            n += nb
            passes += rng.binomial(nb, 1 - e)
        est.append((3 * passes / n - 1) / 2)
    assert np.mean(est) == pytest.approx(q[0], abs=0.01)


def test_violation_stats_nan_when_never_delivering():
    from aced.sim import violation_stats
    rec = {"violation": np.zeros(10), "n_out": np.zeros(10)}
    s = violation_stats(rec)
    assert np.isnan(s["viol_deliv"]) and s["n_deliv"] == 0 and s["deliv_frac"] == 0.0


def test_certification_blocks_large_shortfall():
    from aced.policies import Policy, PolicyConfig
    for mode in ("bound", "detect"):
        pol = Policy(PolicyConfig("c", "adaptive", use_heralds=True, planner="chance",
                                  extra={"certify": 0.05, "certify_mode": mode, "certify_z": 2.0}),
                     NISQ, 0.95, np.random.default_rng(9))
        m = 2 * NISQ.pm * (1 - NISQ.pm)
        pass_true = (1 + 2 * 0.85) / 3          # delivered pairs at F = 0.85, predicted 0.96
        for _ in range(60):
            n = 30
            k = int(round(n * (pass_true * (1 - m) + (1 - pass_true) * m)))
            pol._certify({"counts": {"Z": (n // 3, k // 3), "X": (n // 3, k // 3), "Y": (n // 3, k // 3)},
                          "F_pred": 0.96})
        assert pol.cert_block
        assert not pol.plan(1).deliver


def test_depth_rule_inverts_pauli_rates():
    from aced.policies import Policy, PolicyConfig
    from aced.bell import qber
    rng = np.random.default_rng(10)
    q = np.array([0.9, 0.02, 0.06, 0.02])
    pol = Policy(PolicyConfig("dr", "depthrule", tomo_frac=0.5, extra={"margin": 0.02, "forget": 0.99}),
                 LocalNoise(p1=0, p2=0, pm=0), 0.95, rng)
    eZ, eX, eY = qber(q)
    for _ in range(50):
        pol._depthrule_update({"Z": (1000, int(round(1000 * eZ))), "X": (1000, int(round(1000 * eX))),
                               "Y": (1000, int(round(1000 * eY)))})
    assert np.allclose(pol.estimate(), q, atol=0.005)
