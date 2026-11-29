"""Validate the exact label model against a physical density-matrix simulation."""
import numpy as np
import pytest
from qiskit.quantum_info import Operator
from qiskit import QuantumCircuit

from aced.bell import FRAMES, DEJMPS_FRAME, LocalNoise, distill_round, run_protocol
from aced.circuits import density_matrix_round, frame_unitaries, _conj_perm

NOISES = [LocalNoise(), LocalNoise(p1=0.01), LocalNoise(p2=0.03), LocalNoise(pm=0.04),
          LocalNoise(pmem=0.02), LocalNoise(p1=2e-3, p2=1e-2, pm=1e-2, pmem=5e-3)]


def test_frame_unitaries_realise_all_permutations():
    fu = frame_unitaries()
    for f, (word, U) in enumerate(fu):
        assert _conj_perm(U) == tuple(int(x) for x in FRAMES[f])


def test_dejmps_rotation_is_frame():
    qc = QuantumCircuit(1)
    qc.rx(np.pi / 2, 0)
    U = Operator(qc).data
    assert _conj_perm(U) == tuple(int(x) for x in FRAMES[DEJMPS_FRAME])


@pytest.mark.parametrize("noise", NOISES)
def test_round_matches_density_matrix(noise):
    rng = np.random.default_rng(7)
    for _ in range(4):
        q = rng.dirichlet([12, 1, 1, 1])
        for f in range(6):
            q_lab, p_lab = distill_round(q, f, noise)
            q_dm, p_dm, off = density_matrix_round(q, f, noise)
            assert off < 1e-10, "output left the Bell-diagonal manifold"
            assert abs(p_lab - p_dm) < 1e-10
            assert np.allclose(q_lab, q_dm, atol=1e-10)


def test_two_round_protocol_matches():
    noise = LocalNoise(p1=1e-3, p2=1e-2, pm=1e-2, pmem=2e-3)
    q = np.array([0.86, 0.02, 0.09, 0.03])
    for frames in [(0, 1), (DEJMPS_FRAME, 0), (3, 5)]:
        qq = q.copy()
        for f in frames:
            qq, _, _ = density_matrix_round(qq, f, noise)
        q_lab, _, _ = run_protocol(q, frames, noise)
        assert np.allclose(qq, q_lab, atol=1e-10)
