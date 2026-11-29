"""Bridge between ACED's conventions and SeQUeNCe's Bell-diagonal formalism.

SeQUeNCe stores Bell-diagonal states in (Phi+, Phi-, Psi+, Psi-) = (I, Z, X, Y)
order; ACED uses (I, X, Z, Y).  The map is the same permutation both ways.

A frame-f recurrence round is executed with SeQUeNCe's *own* DEJMPS_BDS
arithmetic (independent implementation, including its gate/readout error
model) plus the local-Clifford relabelling that realises the frame:

    R_f(q) = undo_f( DEJMPS_seq( undo_D( apply_f(q) ) ) )

because SeQUeNCe's DEJMPS returns its output in the rotated DEJMPS convention,
i.e. DEJMPS_seq(x) = core(apply_D(x)) with ``core`` the plain bilateral-CNOT
round (Z undetected).
"""
from __future__ import annotations

import numpy as np

from aced.bell import DEJMPS_FRAME, apply_frame, undo_frame

_PERM = np.array([0, 2, 1, 3])


def seq_to_aced(q_seq) -> np.ndarray:
    return np.asarray(q_seq, dtype=float)[..., _PERM]


def aced_to_seq(q) -> np.ndarray:
    return np.asarray(q, dtype=float)[..., _PERM]


def frame_round_via_sequence(dejmps_protocol, kept_keys, meas_keys, frame: int):
    """Run one frame-f round with SeQUeNCe's DEJMPS_BDS arithmetic.

    ``dejmps_protocol`` is a DEJMPS_BDS instance whose kept/meas memories hold
    the two pairs (keys given explicitly).  The quantum-manager states are
    temporarily relabelled and always restored.
    Returns (p_success, output state in SeQUeNCe order).
    """
    qm = dejmps_protocol.owner.timeline.quantum_manager
    kept0 = np.array(qm.get(kept_keys[0]).state, dtype=float)
    meas0 = np.array(qm.get(meas_keys[0]).state, dtype=float)
    try:
        pre = lambda s: aced_to_seq(undo_frame(apply_frame(seq_to_aced(s), frame), DEJMPS_FRAME))
        qm.set(list(kept_keys), pre(kept0).tolist())
        qm.set(list(meas_keys), pre(meas0).tolist())
        p, out_seq = dejmps_protocol.purification_res()
    finally:
        qm.set(list(kept_keys), kept0.tolist())
        qm.set(list(meas_keys), meas0.tolist())
    out = undo_frame(seq_to_aced(out_seq), frame)
    return float(p), aced_to_seq(out)
