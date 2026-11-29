"""Bell-diagonal algebra and the exact noisy recurrence map.

Conventions
-----------
A two-qubit Bell-diagonal state is a probability vector ``q`` over the four
Bell states, indexed by the Pauli error that maps |Phi+> onto them::

    index  label  Bell state   (x-bit, z-bit)
      0      I      |Phi+>        (0, 0)
      1      X      |Psi+>        (1, 0)
      2      Z      |Phi->        (0, 1)
      3      Y      |Psi->        (1, 1)

i.e. ``index = xbit | (zbit << 1)``.  Composition of Pauli errors is XOR of
indices, so Pauli channels compose by XOR-convolution.

A *frame* is a bilocal Clifford ``U (x) U*`` which leaves |Phi+> invariant and
permutes the three error types.  Every permutation of {X, Y, Z} is reachable
(the single-qubit Clifford group modulo Paulis is S3), giving 6 frames.

One recurrence round in frame ``f``:
    rotate both pairs into frame f -> bilateral CNOT (pair 1 source, pair 2
    target) -> measure pair 2 in Z on both sides -> keep pair 1 iff the
    parities agree -> rotate pair 1 back.
In the rotated frame, errors with x-bit = 1 (X, Y) are *detected*; the Z
error is *undetected* and roughly doubles.  Choosing which physical error is
sent to the undetected slot is the decision ACED optimises.

Everything here is exact for Pauli noise and fully vectorised over leading
axes, so it can be evaluated on thousands of particles x hundreds of actions.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import permutations

import numpy as np

LABELS = ("I", "X", "Z", "Y")
IDX = {l: i for i, l in enumerate(LABELS)}

# ---------------------------------------------------------------------------
# Pauli-channel algebra on the Klein group Z2 x Z2
# ---------------------------------------------------------------------------
_W = np.array([[(-1) ** bin(a & b).count("1") for b in range(4)] for a in range(4)], dtype=float)


def xor_conv(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """XOR-convolution of two distributions over {I,X,Z,Y} (last axis)."""
    return ((p @ _W) * (q @ _W)) @ _W / 4.0


def depolarizing(lam: float) -> np.ndarray:
    """Single-qubit depolarizing channel as an error distribution."""
    return np.array([1 - 3 * lam / 4, lam / 4, lam / 4, lam / 4])


def dephasing(pz: float) -> np.ndarray:
    return np.array([1 - pz, 0.0, pz, 0.0])


def twirled_rotation(alpha: float, n) -> np.ndarray:
    """Pauli twirl of a coherent rotation exp(-i alpha n.sigma / 2).

    Returns the error distribution in (I, X, Z, Y) order.
    """
    nx, ny, nz = np.asarray(n, dtype=float) / np.linalg.norm(n)
    s2 = np.sin(alpha / 2) ** 2
    return np.array([1 - s2, s2 * nx**2, s2 * nz**2, s2 * ny**2])


def werner(F: np.ndarray | float) -> np.ndarray:
    F = np.asarray(F, dtype=float)
    e = (1 - F) / 3
    return np.stack([F, e, e, e], axis=-1)


def twirl_to_werner(q: np.ndarray) -> np.ndarray:
    return werner(q[..., 0])


# ---------------------------------------------------------------------------
# Frames (bilocal Cliffords)
# ---------------------------------------------------------------------------
def _all_frames():
    frames = []
    for img in permutations((1, 2, 3)):
        perm = np.array((0,) + img)  # perm[s] = image of error s under U . U^dag
        frames.append(perm)
    return frames


FRAMES = _all_frames()                       # list of 6 arrays of length 4
N_FRAMES = len(FRAMES)
FRAME_INV = [np.argsort(p) for p in FRAMES]  # inverse permutations
IDENTITY_FRAME = 0                           # perm (0,1,2,3)


def frame_name(f: int) -> str:
    """Name a frame by the physical error that is left *undetected*."""
    inv = FRAME_INV[f]
    undetected = LABELS[inv[IDX["Z"]]]      # error mapped onto the Z slot
    to_x = LABELS[inv[IDX["X"]]]            # error mapped onto the X slot
    return f"U={undetected},X<-{to_x}"


def undetected_error(f: int) -> int:
    return int(FRAME_INV[f][IDX["Z"]])


def apply_frame(q: np.ndarray, f: int) -> np.ndarray:
    """q_rot[perm[s]] = q[s]."""
    return q[..., FRAME_INV[f]]


def undo_frame(q_rot: np.ndarray, f: int) -> np.ndarray:
    return q_rot[..., FRAMES[f]]


# frame whose rotation is Rx(pi/2) (x) Rx(-pi/2): fixes X, swaps Z <-> Y  (DEJMPS)
DEJMPS_FRAME = next(i for i, p in enumerate(FRAMES) if tuple(p) == (0, 1, 3, 2))

# Canonical frames.  Without readout error the round map is symmetric in the
# X and Y slots of the rotated frame (X' = (X^2+Y^2)/N, Y' = 2XY/N), so two
# frames leaving the same error undetected give outputs that differ only by a
# relabelling of the detected errors, which the next frame can absorb: one
# frame per undetected error then generates every reachable (F, yield) pair.
# A readout flip breaks the symmetry (false accepts feed I*X into the X slot
# but Z*X into the Y slot), so with pm > 0 all 6 frames are distinct -- the
# planner therefore searches all 6; CANON_FRAMES is kept for pm = 0 analyses.
CANON_FRAMES = (
    IDENTITY_FRAME,                                                        # Z undetected
    next(i for i, p in enumerate(FRAMES) if tuple(p) == (0, 2, 1, 3)),     # X undetected (H)
    DEJMPS_FRAME,                                                          # Y undetected
)


# ---------------------------------------------------------------------------
# Local (device) noise
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class LocalNoise:
    """Noise of the local operations at each node.

    p1   : single-qubit depolarizing prob. of each frame-rotation gate
    p2   : two-qubit depolarizing prob. of each local CNOT (Alice's and Bob's)
    pm   : readout bit-flip probability of each Z measurement
    pmem : dephasing prob. accumulated by a stored pair per round (waiting for
           the classical parity message)
    pglob: probability that the whole 4-qubit register is fully depolarised
           during the round (SeQUeNCe's BDS gate model: pglob = 1 - gA*gB with
           gA, gB the nodes' gate fidelities)
    idle_x, idle_y, idle_z: Pauli channel suffered by each *input* pair while
           it waits in memory before the round (physical frame); see
           ``memory_idle_channel``.
    idle_levels: optional per-level override: idle_levels[r] = (px, py, pz)
           for the inputs of round r (storage time differs by level in a
           discrete-event network: deeper pairs wait longer for partners).
    final_idle: (px, py, pz) suffered by the output between the last round and
           delivery.
    """

    p1: float = 0.0
    p2: float = 0.0
    pm: float = 0.0
    pmem: float = 0.0
    pglob: float = 0.0
    idle_x: float = 0.0
    idle_y: float = 0.0
    idle_z: float = 0.0
    idle_levels: tuple = ()
    final_idle: tuple = (0.0, 0.0, 0.0)
    pair_corr: float = 0.0    # prob. that the two inputs of a round carry the *same* Pauli error
                              # (burst-correlated pairs; breaks the independence of Prop. 1)
    p1_frame: tuple = ()      # extra single-qubit depolarization after the frame rotation, by the
                              # frame's undetected error (u = X, Z, Y): frame-dependent gate count.
                              # Makes the parity bias beta_f frame dependent (as on ibm_fez).

    def scaled(self, s: float) -> "LocalNoise":
        from dataclasses import replace as _r
        return _r(self, p1=self.p1 * s, p2=self.p2 * s, pm=self.pm * s, pmem=self.pmem * s,
                  pglob=self.pglob * s)

    def idle_at(self, level):
        if level is not None and level < len(self.idle_levels):
            return self.idle_levels[level]
        return (self.idle_x, self.idle_y, self.idle_z)


PERFECT = LocalNoise()

# bilateral CNOT on labels: (x1,z1,x2,z2) -> (x1, z1^z2, x2^x1, z2)
_BCNOT = np.zeros(16, dtype=int)
for s1 in range(4):
    for s2 in range(4):
        x1, z1, x2, z2 = s1 & 1, s1 >> 1, s2 & 1, s2 >> 1
        n1 = x1 | ((z1 ^ z2) << 1)
        n2 = (x2 ^ x1) | (z2 << 1)
        _BCNOT[n1 * 4 + n2] = s1 * 4 + s2   # new[n] = old[_BCNOT[n]]
_XBIT = np.array([0, 1, 0, 1])


def _bc(p, nd):
    """Broadcast a noise parameter against an array with nd dims.

    Scalars pass through; a per-particle array of shape (K,) is aligned with the
    *leading* axis (particles) of the state array.
    """
    p = np.asarray(p, dtype=float)
    return p if p.ndim == 0 else p.reshape(p.shape + (1,) * (nd - p.ndim))


def _depol1(q, p):
    if not np.any(p):
        return q
    p = _bc(p, q.ndim)
    return (1 - 4 * p / 3) * q + (p / 3) * q.sum(axis=-1, keepdims=True)


def _depol2(J, p):
    if not np.any(p):
        return J
    p = _bc(p, J.ndim)
    return (1 - 16 * p / 15) * J + (p / 15) * J.sum(axis=(-2, -1), keepdims=True)


def _depol_global(J, p):
    """With prob. p the joint 2-pair label distribution becomes uniform."""
    if not np.any(p):
        return J
    p = _bc(p, J.ndim)
    return (1 - p) * J + (p / 16) * J.sum(axis=(-2, -1), keepdims=True)


_ZFLIP = np.array([2, 3, 0, 1])   # s -> s ^ Z
_XFLIP = np.array([1, 0, 3, 2])   # s -> s ^ X
_YFLIP = np.array([3, 2, 1, 0])   # s -> s ^ Y


def pauli_idle(q, px, py, pz):
    """Apply a Pauli channel (px, py, pz) to a Bell-diagonal state (last axis)."""
    if not (np.any(px) or np.any(py) or np.any(pz)):
        return q
    px, py, pz = (_bc(v, q.ndim) for v in (px, py, pz))
    return (1 - px - py - pz) * q + px * q[..., _XFLIP] + py * q[..., _YFLIP] + pz * q[..., _ZFLIP]


def memory_idle_channel(t: float, T: float, errors=(1 / 3, 1 / 3, 1 / 3)):
    """Pair-level Pauli channel after both memories idle for t seconds.

    Each memory has independent Pauli rates r_k = errors_k / T (k = X, Y, Z);
    two memories idling for t compose to one channel over 2t.  Returns
    (px, py, pz).
    """
    if T is None or T <= 0 or t <= 0:
        return 0.0, 0.0, 0.0
    rx, ry, rz = (e / T for e in errors)
    tt = 2 * t
    ex = np.exp(-2 * (rx + ry) * tt)
    ey = np.exp(-2 * (rx + rz) * tt)
    ez = np.exp(-2 * (rz + ry) * tt)
    px = (1 - ex - ey + ez) / 4
    py = (1 - ex + ey - ez) / 4
    pz = (1 + ex - ey - ez) / 4
    return float(px), float(py), float(pz)


def deliver(q: np.ndarray, noise: LocalNoise = PERFECT) -> np.ndarray:
    """State actually delivered: output aged by the wait before hand-over."""
    return pauli_idle(q, *noise.final_idle)


def distill_round(q: np.ndarray, f: int, noise: LocalNoise = PERFECT, twirl: bool = False,
                  level: int | None = None):
    """One recurrence round on two identical input pairs.

    Parameters
    ----------
    q : (..., 4) input Bell-diagonal state (both pairs identical)
    f : frame index (0..5)
    noise : LocalNoise; its fields may be scalars or per-particle arrays of
            shape (K,) aligned with the leading axis of ``q``
    twirl : if True, depolarize the inputs to Werner form first (BBPSSW)
    level : round index (0 = raw inputs); selects ``noise.idle_levels[level]``

    Returns
    -------
    q_out : (..., 4) state of the kept pair, conditioned on success
    p_succ : (...,) herald success probability
    """
    q = pauli_idle(q, *noise.idle_at(level))                   # ageing while waiting
    if twirl:
        q = twirl_to_werner(q)
    qr = apply_frame(q, f)
    qr = _depol1(_depol1(qr, noise.p1), noise.p1)           # Alice's and Bob's rotation
    if len(noise.p1_frame):
        pf = noise.p1_frame[undetected_error(f) - 1]
        qr = _depol1(_depol1(qr, pf), pf)
    J = qr[..., :, None] * qr[..., None, :]
    if noise.pair_corr:
        c = noise.pair_corr
        J = (1 - c) * J + c * (qr[..., :, None] * np.eye(4))
    shp = J.shape
    J = J.reshape(shp[:-2] + (16,))[..., _BCNOT].reshape(shp)
    J = _depol2(_depol2(J, noise.p2), noise.p2)            # Alice's and Bob's CNOT
    J = _depol_global(J, noise.pglob)                       # global gate-failure model
    pm = _bc(noise.pm, J.ndim)
    m = 2 * pm * (1 - pm)                                   # observed parity flip
    w = np.where(_XBIT == 0, 1 - m, m)                      # P(observe "equal" | x2)
    kept = (J * w).sum(axis=-1)                             # (..., 4) over s1
    p_succ = kept.sum(axis=-1)
    q_out = kept / p_succ[..., None]
    if np.any(noise.pmem):
        pz = _bc(noise.pmem, q_out.ndim)
        q_out = (1 - pz) * q_out + pz * q_out[..., _ZFLIP]
    return undo_frame(q_out, f), p_succ


def run_protocol(q0: np.ndarray, frames, noise: LocalNoise = PERFECT, twirl: bool = False):
    """Run a recurrence protocol with a sequence of frames.

    Returns final state, list of per-round success probabilities and the
    expected yield (output pairs per raw pair, infinite-pool limit).
    """
    q = np.asarray(q0, dtype=float)
    ps = []
    for r, f in enumerate(frames):
        q, p = distill_round(q, f, noise, twirl, level=r)
        ps.append(p)
    R = len(frames)
    yld = np.prod(np.stack(ps), axis=0) / 2**R if R else np.ones(q.shape[:-1])
    return q, ps, yld


# ---------------------------------------------------------------------------
# Figures of merit
# ---------------------------------------------------------------------------
def h2(x):
    x = np.clip(x, 1e-15, 1 - 1e-15)
    return -x * np.log2(x) - (1 - x) * np.log2(1 - x)


def qber(q: np.ndarray):
    """QBER in the Z, X and Y bases for a Bell-diagonal state."""
    eZ = q[..., 1] + q[..., 3]   # X, Y anticommute with Z(x)Z
    eX = q[..., 2] + q[..., 3]   # Z, Y anticommute with X(x)X
    eY = q[..., 1] + q[..., 2]   # X, Z anticommute with Y(x)Y
    return eZ, eX, eY


def key_fraction(q: np.ndarray) -> np.ndarray:
    """Asymptotic BB84/BBM92 (Shor-Preskill) secret fraction, best pair of bases."""
    eZ, eX, eY = qber(q)
    r = np.maximum.reduce([1 - h2(eZ) - h2(eX), 1 - h2(eZ) - h2(eY), 1 - h2(eX) - h2(eY)])
    return np.clip(r, 0.0, None)


def hashing_yield(q: np.ndarray) -> np.ndarray:
    """1 - S(rho) for a Bell-diagonal state (one-way hashing rate)."""
    qq = np.clip(q, 1e-15, 1)
    return np.clip(1 + (qq * np.log2(qq)).sum(axis=-1), 0.0, None)
