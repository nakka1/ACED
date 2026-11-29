"""Exact density-matrix 'truth' for physics outside ACED's Pauli model.

ACED models every pair as Bell-diagonal (Pauli-twirled).  Here the link and
the memories are simulated without that assumption:

* coherent residual rotation exp(-i alpha n.sigma/2) on Alice's photon,
  *not* twirled (the pair keeps Bell-basis coherences);
* amplitude damping of the stored qubits between rounds (non-unital, T1-like);

and each recurrence round is executed on the full 4-qubit density matrix
(frame rotation U (x) U*, local CNOTs with two-qubit depolarising noise, Z
readout with flips, post-selection, partial trace).  Pure numpy, big-endian
qubit order [A1, B1, A2, B2].
"""
from __future__ import annotations

import numpy as np

from .bell import LocalNoise, xor_conv
from .circuits import frame_unitaries

I2 = np.eye(2, dtype=complex)
X = np.array([[0, 1], [1, 0]], dtype=complex)
Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
Z = np.diag([1, -1]).astype(complex)
PAULIS = {"I": I2, "X": X, "Y": Y, "Z": Z}
PHI_PLUS = np.array([1, 0, 0, 1], dtype=complex) / np.sqrt(2)
# Bell basis as errors on Alice (big-endian: A is the first qubit) in ACED order I, X, Z, Y
BELL = np.stack([np.kron(PAULIS[l], I2) @ PHI_PLUS for l in ("I", "X", "Z", "Y")], axis=1)


def _op_on(op, k, n):
    mats = [I2] * n
    mats[k] = op
    out = mats[0]
    for m in mats[1:]:
        out = np.kron(out, m)
    return out


def _apply_1q_kraus(rho, kraus, k, n):
    return sum(_op_on(K, k, n) @ rho @ _op_on(K, k, n).conj().T for K in kraus)


def _depol1_kraus(p):
    return [np.sqrt(1 - p) * I2] + [np.sqrt(p / 3) * P for P in (X, Y, Z)]


def _cnot(c, t, n):
    dim = 2 ** n
    U = np.zeros((dim, dim))
    for i in range(dim):
        bits = [(i >> (n - 1 - q)) & 1 for q in range(n)]
        if bits[c]:
            bits[t] ^= 1
        j = sum(b << (n - 1 - q) for q, b in enumerate(bits))
        U[j, i] = 1
    return U


_CNOTS = _cnot(0, 2, 4) @ _cnot(1, 3, 4)          # Alice A1->A2, Bob B1->B2
_P2 = [np.kron(PAULIS[a], PAULIS[b]) for a in "IXYZ" for b in "IXYZ"]


def _depol2_on(rho, p, qa, qb):
    """Two-qubit depolarising on qubits (qa, qb) of the 4-qubit register."""
    if p == 0:
        return rho
    out = (1 - p) * rho
    for idx, P in enumerate(_P2):
        if idx == 0:
            continue
        a, b = divmod(idx, 4)
        op = _op_on(PAULIS["IXYZ"[a]], qa, 4) @ _op_on(PAULIS["IXYZ"[b]], qb, 4)
        out = out + (p / 15) * op @ rho @ op.conj().T
    return out


def bell_diag(rho2):
    """Bell-basis populations (ACED order I, X, Z, Y) of a 2-qubit state."""
    return np.real(np.einsum("ia,ij,ja->a", BELL.conj(), rho2, BELL))


def fidelity(rho2):
    return float(np.real(PHI_PLUS.conj() @ rho2 @ PHI_PLUS))


def correlators(rho2):
    """(<ZZ>, <XX>, <YY>) of a 2-qubit state."""
    return tuple(float(np.real(np.trace(np.kron(P, P) @ rho2))) for P in (Z, X, Y))


def raw_pair(alpha, n, lam, pz, twirl=False):
    """Physical raw pair: coherent rotation on Alice, then depolarising + dephasing."""
    if twirl:
        from .link import raw_state
        q = raw_state(alpha, n, lam, pz)
        return sum(q[i] * np.outer(BELL[:, i], BELL[:, i].conj()) for i in range(4))
    nx, ny, nz = np.asarray(n) / np.linalg.norm(n)
    U = np.cos(alpha / 2) * I2 - 1j * np.sin(alpha / 2) * (nx * X + ny * Y + nz * Z)
    psi = np.kron(U, I2) @ PHI_PLUS
    rho = np.outer(psi, psi.conj())
    rho = _apply_1q_kraus(rho, _depol1_kraus(3 * lam / 4), 0, 2)  # depolarizing(lam) as in bell.py
    rho = _apply_1q_kraus(rho, [np.sqrt(1 - pz) * I2, np.sqrt(pz) * Z], 0, 2)
    return rho


def amplitude_damp_pair(rho2, gamma):
    if gamma <= 0:
        return rho2
    s = np.sqrt(1 - gamma)
    K = [np.array([[1, 0], [0, s]], dtype=complex), np.array([[0, np.sqrt(gamma)], [0, 0]], dtype=complex)]
    rho2 = _apply_1q_kraus(rho2, K, 0, 2)
    return _apply_1q_kraus(rho2, K, 1, 2)


def twirled_amplitude_damping_pair(gamma):
    """Pauli-twirled amplitude damping on both qubits, as a pair error distribution (I,X,Z,Y)."""
    s = np.sqrt(1 - gamma)
    single = np.array([(1 + s) ** 2 / 4, gamma / 4, (1 - s) ** 2 / 4, gamma / 4])
    return xor_conv(single, single)


def dm_round(rho2, frame: int, noise: LocalNoise):
    """One recurrence round on two copies of rho2. Returns (rho_out, p_success)."""
    _, U = frame_unitaries()[frame]
    rho = np.kron(rho2, rho2)                                  # [A1,B1,A2,B2]
    R = np.kron(np.kron(U, U.conj()), np.kron(U, U.conj()))
    rho = R @ rho @ R.conj().T
    if noise.p1:
        for k in range(4):
            rho = _apply_1q_kraus(rho, _depol1_kraus(noise.p1), k, 4)
    rho = _CNOTS @ rho @ _CNOTS.T
    rho = _depol2_on(rho, noise.p2, 0, 2)
    rho = _depol2_on(rho, noise.p2, 1, 3)
    if noise.pglob:
        rho = (1 - noise.pglob) * rho + noise.pglob * np.trace(rho) * np.eye(16) / 16
    m = 2 * noise.pm * (1 - noise.pm)
    kept = np.zeros((4, 4), dtype=complex)
    r4 = rho.reshape(2, 2, 2, 2, 2, 2, 2, 2)
    for a in (0, 1):
        for b in (0, 1):
            w = 1 - m if a == b else m
            kept += w * r4[:, :, a, b, :, :, a, b].reshape(4, 4)
    p = float(np.real(np.trace(kept)))
    out = kept / p
    Ub = np.kron(U, U.conj())
    out = Ub.conj().T @ out @ Ub                               # rotate back
    return out, p


def run_dm_protocol(rho2, frames, noise: LocalNoise, gamma_idle: float = 0.0):
    ps = []
    for f in frames:
        rho2 = amplitude_damp_pair(rho2, gamma_idle)
        rho2, p = dm_round(rho2, f, noise)
        ps.append(p)
    return rho2, ps


def simulate_dm(policy, rho_raw: list, noise_true: LocalNoise, F_target: float, N: int, rng,
                gamma_idle: float = 0.0, q_model: np.ndarray | None = None):
    """Epoch loop like sim.simulate, with density-matrix truth."""
    T = len(rho_raw)
    rec = {k: np.zeros(T) for k in ("goodput", "F_out", "depth", "violation", "est_err", "n_out", "abstain")}
    m_ro = 2 * noise_true.pm * (1 - noise_true.pm)
    for t in range(T):
        rho = rho_raw[t]
        policy.q_true_now = q_model[t] if q_model is not None else bell_diag(rho)
        plan = policy.plan(t)
        a = plan.action
        obs = {"action": a, "heralds": [], "probes": [], "tomo": {}}
        n_tomo = int(round(plan.tomo_frac * N / 3)) * 3
        if n_tomo:
            zz, xx, yy = correlators(rho)
            for b, e in zip("ZXY", ((1 - zz) / 2, (1 - xx) / 2, (1 + yy) / 2)):
                n = n_tomo // 3
                obs["tomo"][b] = (n, int(rng.binomial(n, e * (1 - m_ro) + (1 - e) * m_ro)))
        pool = N - n_tomo
        r2 = rho
        for f in a.frames:
            n_att = pool // 2
            r2 = amplitude_damp_pair(r2, gamma_idle)
            r2, p = dm_round(r2, f, noise_true)
            s = int(rng.binomial(n_att, min(max(p, 0.0), 1.0))) if n_att else 0
            obs["heralds"].append((n_att, s))
            pool = s
        F = fidelity(r2)
        ok = F >= F_target
        out = pool if getattr(plan, "deliver", True) else 0
        rec["goodput"][t] = out * ok / N
        rec["F_out"][t] = F
        rec["depth"][t] = a.depth
        rec["violation"][t] = float((not ok) and out > 0)
        rec["n_out"][t] = out
        rec["abstain"][t] = float(not getattr(plan, "deliver", True))
        policy.observe(obs)
        est = policy.estimate()
        rec["est_err"][t] = np.nan if est is None else 0.5 * np.abs(est - bell_diag(rho)).sum()
    return rec
