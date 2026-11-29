"""Density-matrix truth engine: consistency with the label model and with Qiskit."""
import numpy as np

from aced.bell import LocalNoise, distill_round
from aced.link import raw_state
from aced.dmtruth import bell_diag, dm_round, fidelity, raw_pair

NOISE = LocalNoise(p1=1e-3, p2=1e-2, pm=1e-2)


def test_bell_diagonal_inputs_match_label_model():
    rng = np.random.default_rng(0)
    for _ in range(3):
        n = rng.normal(size=3)
        q = raw_state(0.6, n, 0.04, 0.015)
        rho = raw_pair(0.6, n, 0.04, 0.015, twirl=True)
        assert np.allclose(bell_diag(rho), q)
        for f in range(6):
            out, p = dm_round(rho, f, NOISE)
            q_out, p_lab = distill_round(q, f, NOISE)
            assert np.isclose(p, p_lab, atol=1e-12)
            assert np.allclose(bell_diag(out), q_out, atol=1e-12)


def test_coherent_input_same_populations_same_first_herald():
    """Heralds of round 1 depend only on Bell-diagonal correlators."""
    rng = np.random.default_rng(1)
    n = rng.normal(size=3)
    rho_c = raw_pair(0.7, n, 0.04, 0.015, twirl=False)
    rho_t = raw_pair(0.7, n, 0.04, 0.015, twirl=True)
    assert np.allclose(bell_diag(rho_c), bell_diag(rho_t))
    assert np.isclose(fidelity(rho_c), fidelity(rho_t))
    for f in range(6):
        _, pc = dm_round(rho_c, f, NOISE)
        _, pt = dm_round(rho_t, f, NOISE)
        assert np.isclose(pc, pt, atol=1e-12)


def _random_rho(rng, rank=4):
    G = rng.normal(size=(4, rank)) + 1j * rng.normal(size=(4, rank))
    rho = G @ G.conj().T
    return rho / np.trace(rho)


def test_theorem_bilateral_pauli_covariance_general_states():
    """Any two-qubit input: heralds and Bell populations of every round depend
    only on the input's Bell populations (multi-round, all frames, Pauli noise)."""
    from aced.dmtruth import BELL
    rng = np.random.default_rng(11)
    noise = LocalNoise(p1=2e-3, p2=1e-2, pm=2e-2, pglob=0.01)
    for _ in range(12):
        rho = _random_rho(rng)
        q = bell_diag(rho)
        twirled = sum(q[i] * np.outer(BELL[:, i], BELL[:, i].conj()) for i in range(4))
        frames = rng.integers(0, 6, size=3)
        a, b = rho, twirled
        for f in frames:
            a, pa = dm_round(a, int(f), noise)
            b, pb = dm_round(b, int(f), noise)
            assert np.isclose(pa, pb, atol=1e-12)
            assert np.allclose(bell_diag(a), bell_diag(b), atol=1e-12)


def test_amplitude_damping_breaks_covariance():
    from aced.dmtruth import BELL, amplitude_damp_pair
    rng = np.random.default_rng(12)
    rho = _random_rho(rng)
    q = bell_diag(rho)
    twirled = sum(q[i] * np.outer(BELL[:, i], BELL[:, i].conj()) for i in range(4))
    da = bell_diag(amplitude_damp_pair(rho, 0.1))
    db = bell_diag(amplitude_damp_pair(twirled, 0.1))
    assert np.abs(da - db).max() > 1e-4


def _general_pauli_round(rho2, frame, pre, post, m):
    """One round with *arbitrary* Pauli noise: `pre` is a distribution over 4-qubit
    Paulis applied after the frame rotation, `post` one applied after the CNOTs
    (both correlated across all four qubits), m the parity-flip probability."""
    from itertools import product
    from aced.circuits import frame_unitaries
    from aced.dmtruth import PAULIS, _CNOTS
    labs = list(product("IXYZ", repeat=4))
    ops = []
    for l in labs:
        o = PAULIS[l[0]]
        for c in l[1:]:
            o = np.kron(o, PAULIS[c])
        ops.append(o)
    _, U = frame_unitaries()[frame]
    rho = np.kron(rho2, rho2)
    R = np.kron(np.kron(U, U.conj()), np.kron(U, U.conj()))
    rho = R @ rho @ R.conj().T
    rho = sum(w * o @ rho @ o.conj().T for w, o in zip(pre, ops) if w > 0)
    rho = _CNOTS @ rho @ _CNOTS.T
    rho = sum(w * o @ rho @ o.conj().T for w, o in zip(post, ops) if w > 0)
    kept = np.zeros((4, 4), dtype=complex)
    r4 = rho.reshape(2, 2, 2, 2, 2, 2, 2, 2)
    for a in (0, 1):
        for b in (0, 1):
            kept += (1 - m if a == b else m) * r4[:, :, a, b, :, :, a, b].reshape(4, 4)
    p = float(np.real(np.trace(kept)))
    Ub = np.kron(U, U.conj())
    return Ub.conj().T @ (kept / p) @ Ub, p


def test_prop1_prop2_under_arbitrary_correlated_pauli_noise():
    """Proposition 1 (heralds and output populations depend only on input Bell
    populations) and Proposition 2 (herald depends only on x_u) for correlated,
    non-depolarising Pauli noise."""
    from aced.bell import undetected_error
    from aced.dmtruth import BELL
    rng = np.random.default_rng(11)
    for trial in range(3):
        pre = np.r_[1.0, np.zeros(255)] * 0.9 + 0.1 * rng.dirichlet(np.ones(256))
        post = np.r_[1.0, np.zeros(255)] * 0.9 + 0.1 * rng.dirichlet(np.ones(256))
        m = 0.02
        rho = _random_rho(rng)
        rho = 0.3 * rho + 0.7 * np.outer(BELL[:, 0], BELL[:, 0].conj())     # generic, non-Bell-diagonal
        q = bell_diag(rho)
        rho_bd = sum(q[i] * np.outer(BELL[:, i], BELL[:, i].conj()) for i in range(4))
        for f in range(6):
            out_a, pa = _general_pauli_round(rho, f, pre, post, m)
            out_b, pb = _general_pauli_round(rho_bd, f, pre, post, m)
            assert np.isclose(pa, pb, atol=1e-12)
            assert np.allclose(bell_diag(out_a), bell_diag(out_b), atol=1e-12)
            # Proposition 2: another state with the same x_u gives the same herald
            u = undetected_error(f)
            others = [i for i in (1, 2, 3) if i != u]
            q2 = q.copy()
            tot = q[others[0]] + q[others[1]]
            q2[others[0]], q2[others[1]] = 0.8 * tot, 0.2 * tot
            rho2 = sum(q2[i] * np.outer(BELL[:, i], BELL[:, i].conj()) for i in range(4))
            _, pc = _general_pauli_round(rho2, f, pre, post, m)
            assert np.isclose(pa, pc, atol=1e-12)
