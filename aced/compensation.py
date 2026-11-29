"""Local-unitary compensation of link errors, and a link model with a non-compensable part.

A pair is (E (x) id)(|Phi+><Phi+|) with a unital single-qubit channel E on Alice's photon. E is
described by the 3x3 block M of its Pauli transfer matrix (E(s.sigma) = (M s).sigma). Then

    F = (1 + tr M) / 4,

and the Bell populations (I, X, Z, Y) are those of the Pauli twirl of E:
    p_I = (1+M11+M22+M33)/4, p_X = (1+M11-M22-M33)/4, p_Y = (1-M11+M22-M33)/4, p_Z = (1-M11-M22+M33)/4.

A local unitary V on Alice maps M -> R_V M with R_V in SO(3) (a unitary on Bob is equivalent for
|Phi+>), so the best compensation achieves

    F_comp = (1 + s1 + s2 + sgn(det M) s3) / 4,         s_i = singular values of M (Kabsch),

and the compensation gain is G = F_comp - F >= 0. G = 0 exactly when M is symmetric positive
semi-definite (or, for det M < 0, symmetric with a single negative eigenvalue of smallest modulus).

Physical channels
  rotation R_n(alpha)               : M = R_n(alpha),  G = sin^2(alpha/2) (fully reversible)
  PMD dephasing about n             : frequency-dependent rotation exp(-i omega tau n.sigma/2)
                                      averaged over the photon spectrum. With a zero-mean Gaussian
                                      angle theta = omega tau of rms sigma_theta the channel is
                                      rho -> (1-p) rho + p (n.sigma) rho (n.sigma),
                                      p = (1 - exp(-sigma_theta^2/2)) / 2.
                                      M = diag-in-n-frame(1, 1-2p, 1-2p) is symmetric PSD -> G = 0.
                                      Its Bell populations equal those of a rotation with
                                      sin^2(alpha/2) = p about the same axis.
  depolarizing lam, dephasing pz    : symmetric PSD, commute with every rotation of the pair frame.
"""
from __future__ import annotations

import numpy as np

_D = np.diag([1.0, 1.0, 1.0])


def rot(n, alpha):
    """SO(3) rotation about unit axis n by angle alpha (Rodrigues)."""
    n = np.asarray(n, float) / np.linalg.norm(n)
    K = np.array([[0, -n[2], n[1]], [n[2], 0, -n[0]], [-n[1], n[0], 0]])
    return np.eye(3) + np.sin(alpha) * K + (1 - np.cos(alpha)) * K @ K


def M_rotation(alpha, n):
    return rot(n, alpha)


def M_axis_dephasing(p, n):
    """rho -> (1-p) rho + p (n.sigma) rho (n.sigma): keeps the n component, shrinks the rest by 1-2p."""
    n = np.asarray(n, float) / np.linalg.norm(n)
    P = np.outer(n, n)
    return P + (1 - 2 * p) * (np.eye(3) - P)


def M_depolarizing(lam):
    return (1 - lam) * np.eye(3)


def M_dephasing_z(pz):
    return np.diag([1 - 2 * pz, 1 - 2 * pz, 1.0])


def populations(M):
    """Bell populations (ACED order I, X, Z, Y)."""
    a, b, c = M[0, 0], M[1, 1], M[2, 2]
    return np.array([(1 + a + b + c), (1 + a - b - c), (1 - a - b + c), (1 - a + b - c)]) / 4


def fidelity(M):
    return (1 + np.trace(M)) / 4


def best_rotation(M):
    """R in SO(3) maximizing tr(R M) (Kabsch)."""
    U, s, Wt = np.linalg.svd(M)
    d = np.sign(np.linalg.det(Wt.T @ U.T))
    return Wt.T @ np.diag([1.0, 1.0, d]) @ U.T


def compensation_gain(M):
    R = best_rotation(M)
    return fidelity(R @ M) - fidelity(M)


def pmd_p_from_equivalent_angle(alpha):
    """Dephasing strength p whose Bell populations equal those of a rotation by alpha."""
    return np.sin(alpha / 2) ** 2


def pmd_sigma_theta(p):
    """rms differential phase sigma_theta = tau * sigma_omega giving dephasing p."""
    return np.sqrt(-2 * np.log(1 - 2 * p))


def link_M(alpha_coh, m, p_pmd, n, lam, pz):
    """Channel on Alice's photon: coherent rotation, PMD dephasing, source depolarization,
    memory dephasing (all unital; the last two commute with everything relevant here)."""
    M = M_rotation(alpha_coh, m) if alpha_coh else np.eye(3)
    if p_pmd:
        M = M_axis_dephasing(p_pmd, n) @ M
    return M_dephasing_z(pz) @ M_depolarizing(lam) @ M


# ---------------------------------------------------------------- tomographic compensation
class TomoCompensator:
    """Tracks the correlation block M of the raw pairs from sacrificed pairs measured in the nine
    local Pauli settings, with exponential forgetting, and applies the Kabsch correction.

    Each sacrificed pair gives one +-1 outcome of one setting (i, j); readout flips the parity
    with probability m, which only rescales M and does not change the correction."""

    def __init__(self, forget=0.9, m_ro=0.0, rng=None):
        self.forget = forget
        self.m_ro = m_ro
        self.rng = rng or np.random.default_rng()
        self.S = np.zeros((3, 3))     # discounted sum of outcomes
        self.W = np.zeros((3, 3))     # discounted counts
        self.R = np.eye(3)

    def measure(self, M_true, n_pairs):
        """Sacrifice n_pairs of the raw (uncorrected) state, spread over the nine settings."""
        k = n_pairs // 9
        if k == 0:
            return
        Mm = (1 - 2 * self.m_ro) * M_true
        p_plus = (1 + np.clip(Mm, -1, 1)) / 2
        plus = self.rng.binomial(k, p_plus)
        self.S = self.forget * self.S + (2 * plus - k)
        self.W = self.forget * self.W + k
        Mhat = self.S / np.maximum(self.W, 1e-12)
        self.R = best_rotation(Mhat)
