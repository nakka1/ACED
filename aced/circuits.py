"""Circuit-level implementation of one ACED recurrence round (Qiskit).

Two uses:
1. ``density_matrix_round`` - independent 4-qubit density-matrix simulation of
   the physical circuit (gates, Kraus noise, noisy readout, post-selection).
   It is used to validate the exact label model in ``bell.py``.
2. ``herald_circuits`` - executable circuits (Pauli-sampled Bell-diagonal
   inputs) for a simulator with a device noise model or for IBM hardware.

Qubit layout: 0 = A1, 1 = B1 (kept pair), 2 = A2, 3 = B2 (sacrificed pair).
Alice owns {0, 2}, Bob owns {1, 3}.
"""
from __future__ import annotations

from functools import lru_cache
from itertools import product

import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import DensityMatrix, Kraus, Operator, Pauli, partial_trace

from .bell import FRAMES, LABELS, LocalNoise

_PAULI_MATS = {l: Pauli(l).to_matrix() for l in ("I", "X", "Y", "Z")}
_H = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
_S = np.diag([1, 1j])


def _conj_perm(U: np.ndarray) -> tuple:
    """Permutation induced on error labels (I,X,Z,Y) by P -> U P U^dag."""
    perm = [0]
    for l in LABELS[1:]:
        M = U @ _PAULI_MATS[l] @ U.conj().T
        for j, m in enumerate(LABELS):
            if m == "I":
                continue
            ov = np.trace(_PAULI_MATS[m].conj().T @ M) / 2
            if abs(abs(ov) - 1) < 1e-9:
                perm.append(j)
                break
    return tuple(perm)


@lru_cache(maxsize=None)
def frame_unitaries():
    """For each of the 6 frames, a single-qubit Clifford U (as a gate string
    over {h, s}) and its matrix."""
    found = {}
    for length in range(0, 5):
        for word in product("hs", repeat=length):
            U = np.eye(2, dtype=complex)
            for g in word:
                U = (_H if g == "h" else _S) @ U
            p = _conj_perm(U)
            if p not in found:
                found[p] = ("".join(word), U)
        if len(found) == 6:
            break
    out = []
    for perm in FRAMES:
        out.append(found[tuple(int(x) for x in perm)])
    return out


def _apply_gate_string(qc: QuantumCircuit, word: str, qubit: int, dagger=False, conj=False):
    """Append U (or U^dag, or U*) built from h/s letters (applied left to right)."""
    gates = list(word)
    if dagger:
        gates = gates[::-1]
    for g in gates:
        if g == "h":
            qc.h(qubit)
        else:
            # S* = Sdg ; (S)^dag = Sdg ; (S*)^dag = S
            use_sdg = dagger ^ conj
            qc.sdg(qubit) if use_sdg else qc.s(qubit)


# ---------------------------------------------------------------------------
# Kraus channels
# ---------------------------------------------------------------------------
def _pauli_kraus(probs: dict) -> Kraus:
    return Kraus([np.sqrt(p) * _PAULI_MATS[l] for l, p in probs.items() if p > 0])


def _depol1(p):
    return _pauli_kraus({"I": 1 - p, "X": p / 3, "Y": p / 3, "Z": p / 3})


def _depol2(p):
    ops = []
    for a, b in product("IXYZ", repeat=2):
        w = 1 - p if a == b == "I" else p / 15
        ops.append(np.sqrt(w) * Pauli(a + b).to_matrix())
    return Kraus(ops)


def bell_diag_pair_error(q) -> Kraus:
    """Kraus map on Alice's qubit that turns |Phi+> into sum_s q_s |B_s><B_s|."""
    return _pauli_kraus({l: q[i] for i, l in enumerate(LABELS)})


# ---------------------------------------------------------------------------
# 1. density-matrix validation
# ---------------------------------------------------------------------------
def _bell_prep() -> QuantumCircuit:
    qc = QuantumCircuit(4)
    qc.h(0); qc.cx(0, 1)
    qc.h(2); qc.cx(2, 3)
    return qc


def _bell_coeffs(rho2: DensityMatrix):
    """Bell-diagonal coefficients (I,X,Z,Y order) and max off-diagonal magnitude."""
    phi = np.array([1, 0, 0, 1]) / np.sqrt(2)
    basis = []
    for l in LABELS:
        # error on Alice = qubit 0 of the 2-qubit state (little-endian: rightmost)
        P = np.kron(np.eye(2), _PAULI_MATS[l])
        basis.append(P @ phi)
    B = np.stack(basis, axis=1)
    M = B.conj().T @ rho2.data @ B
    diag = np.real(np.diag(M))
    off = np.max(np.abs(M - np.diag(np.diag(M))))
    return diag, off


def density_matrix_round(q, frame: int, noise: LocalNoise):
    """Physically simulate one round; returns (q_out, p_succ, max_offdiag)."""
    word, _ = frame_unitaries()[frame]
    rho = DensityMatrix(_bell_prep())
    err = bell_diag_pair_error(q)
    rho = rho.evolve(err, qargs=[0]).evolve(err, qargs=[2])

    # frame rotation: U on Alice's qubits, U* on Bob's
    rot = QuantumCircuit(4)
    for a in (0, 2):
        _apply_gate_string(rot, word, a)
    for b in (1, 3):
        _apply_gate_string(rot, word, b, conj=True)
    rho = rho.evolve(rot)
    if noise.p1:
        for k in range(4):
            rho = rho.evolve(_depol1(noise.p1), qargs=[k])
    cx = QuantumCircuit(4)
    cx.cx(0, 2)
    cx.cx(1, 3)
    rho = rho.evolve(cx)
    if noise.p2:
        rho = rho.evolve(_depol2(noise.p2), qargs=[0, 2]).evolve(_depol2(noise.p2), qargs=[1, 3])

    # Z measurement of qubits 2, 3 with readout flips; keep if observed equal
    pm = noise.pm
    kept = None
    p_succ = 0.0
    for a, b in product((0, 1), repeat=2):
        proj = np.zeros((16, 16))
        for idx in range(16):
            if ((idx >> 2) & 1) == a and ((idx >> 3) & 1) == b:
                proj[idx, idx] = 1
        sub = proj @ rho.data @ proj
        # P(observed equal | true a, b)
        w = (1 - pm) ** 2 + pm**2 if a == b else 2 * pm * (1 - pm)
        term = w * sub
        kept = term if kept is None else kept + term
    p_succ = float(np.real(np.trace(kept)))
    rho_k = partial_trace(DensityMatrix(kept / p_succ), [2, 3])
    if noise.pmem:
        rho_k = rho_k.evolve(_pauli_kraus({"I": 1 - noise.pmem, "Z": noise.pmem}), qargs=[0])
    # undo frame
    und = QuantumCircuit(2)
    _apply_gate_string(und, word, 0, dagger=True)
    _apply_gate_string(und, word, 1, dagger=True, conj=True)
    rho_k = rho_k.evolve(und)
    q_out, off = _bell_coeffs(rho_k)
    return q_out, p_succ, off


# ---------------------------------------------------------------------------
# 2. executable herald circuits
# ---------------------------------------------------------------------------
def herald_circuit(e1: str, e2: str, frame: int, measure_output: bool = True) -> QuantumCircuit:
    """Circuit for one Pauli-sampled input (errors e1 on pair 1, e2 on pair 2).

    Classical bits: c0, c1 = Z readout of qubits 2, 3 (herald);
    c2, c3 = Bell-basis readout of the kept pair (if measure_output).
    """
    word, _ = frame_unitaries()[frame]
    nc = 4 if measure_output else 2
    qc = QuantumCircuit(4, nc)
    qc.h(0); qc.cx(0, 1)
    qc.h(2); qc.cx(2, 3)
    for qb, e in ((0, e1), (2, e2)):
        if e == "X":
            qc.x(qb)
        elif e == "Z":
            qc.z(qb)
        elif e == "Y":
            qc.y(qb)
    for a in (0, 2):
        _apply_gate_string(qc, word, a)
    for b in (1, 3):
        _apply_gate_string(qc, word, b, conj=True)
    qc.cx(0, 2)
    qc.cx(1, 3)
    qc.measure(2, 0)
    qc.measure(3, 1)
    if measure_output:
        _apply_gate_string(qc, word, 0, dagger=True)
        _apply_gate_string(qc, word, 1, dagger=True, conj=True)
        qc.cx(0, 1)
        qc.h(0)
        qc.measure(0, 2)   # z-bit of the Bell label
        qc.measure(1, 3)   # x-bit of the Bell label
    return qc


def control_circuit(e1: str, e2: str) -> QuantumCircuit:
    """Same preparation and read-out as ``herald_circuit`` but without the round (no frame, no
    CNOTs): isolates preparation and measurement noise. Ideal outcome: herald parity even iff
    e2 in {I, Z}; Bell label of the kept pair = e1. Same classical-bit layout."""
    qc = QuantumCircuit(4, 4)
    qc.h(0); qc.cx(0, 1)
    qc.h(2); qc.cx(2, 3)
    for qb, e in ((0, e1), (2, e2)):
        if e == "X":
            qc.x(qb)
        elif e == "Z":
            qc.z(qb)
        elif e == "Y":
            qc.y(qb)
    qc.measure(2, 0)
    qc.measure(3, 1)
    qc.cx(0, 1)
    qc.h(0)
    qc.measure(0, 2)
    qc.measure(1, 3)
    return qc


def herald_statistics(counts_by_err: dict, q) -> dict:
    """Mix per-error-pattern counts with Bell-diagonal weights.

    counts_by_err[(e1, e2)] = qiskit counts dict (bitstring 'c3c2c1c0').
    Returns herald success probability and conditional Bell distribution of
    the kept pair (as measured, including readout noise of the Bell measurement).
    """
    p_succ = 0.0
    out = np.zeros(4)
    for (e1, e2), counts in counts_by_err.items():
        w = q[LABELS.index(e1)] * q[LABELS.index(e2)]
        shots = sum(counts.values())
        for bits, c in counts.items():
            bits = bits.replace(" ", "")
            c0, c1 = int(bits[-1]), int(bits[-2])
            if c0 != c1:
                continue
            p_succ += w * c / shots
            if len(bits) >= 4:
                zb, xb = int(bits[-3]), int(bits[-4])
                out[xb | (zb << 1)] += w * c / shots
    if out.sum() > 0:
        out = out / out.sum()
    return {"p_succ": p_succ, "q_out_measured": out}
