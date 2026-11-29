"""Cross-implementation check: ACED's round vs SeQUeNCe's own purification code.

SeQUeNCe (>= 1.2) ships independent DEJMPS_BDS and BBPSSW_BDS implementations
with a global gate-failure model (prob. 1 - gA*gB of full depolarisation) and
per-node readout errors.  With LocalNoise(pglob=1-gA*gB, pm=1-eta) ACED's label
model must reproduce them exactly, for every frame.
"""
import numpy as np
import pytest

sequence = pytest.importorskip("sequence")
pytest.importorskip("sequence.entanglement_management.purification.dejmps_bds",
                    reason="needs SeQUeNCe >= 1.2 (DEJMPS_BDS)")

from sequence.constants import BELL_DIAGONAL_STATE_FORMALISM  # noqa: E402
from sequence.components.memory import MemoryArray  # noqa: E402
from sequence.entanglement_management.purification import BBPSSW_BDS, DEJMPS_BDS  # noqa: E402
from sequence.kernel.timeline import Timeline  # noqa: E402
from sequence.topology.node import Node  # noqa: E402

from aced.bell import DEJMPS_FRAME, LocalNoise, apply_frame, distill_round  # noqa: E402
from aced_seq.bridge import aced_to_seq, frame_round_via_sequence, seq_to_aced  # noqa: E402


def _setup(g, eta, q_kept, q_meas):
    tl = Timeline(formalism=BELL_DIAGONAL_STATE_FORMALISM)
    a = Node("a", tl, gate_fid=g, meas_fid=eta)
    b = Node("b", tl, gate_fid=g, meas_fid=eta)
    ma = MemoryArray("a.mem", tl, num_memories=2)
    mb = MemoryArray("b.mem", tl, num_memories=2)
    qm = tl.quantum_manager
    kept = [ma[0].qstate_key, mb[0].qstate_key]
    meas = [ma[1].qstate_key, mb[1].qstate_key]
    qm.set(kept, list(aced_to_seq(q_kept)))
    qm.set(meas, list(aced_to_seq(q_meas)))
    return a, b, ma, kept, meas


@pytest.mark.parametrize("g,eta", [(1.0, 1.0), (0.98, 1.0), (1.0, 0.97), (0.97, 0.985)])
def test_dejmps_matches_sequence(g, eta):
    rng = np.random.default_rng(1)
    for _ in range(5):
        q = rng.dirichlet([14, 1, 1, 1])
        a, b, ma, kept, meas = _setup(g, eta, q, q)
        prot = DEJMPS_BDS(a, "ep", ma[0], ma[1])
        prot.remote_node_name = "b"
        p_seq, out_seq = prot.purification_res()
        noise = LocalNoise(pglob=1 - g * g, pm=1 - eta)
        out, p = distill_round(q, DEJMPS_FRAME, noise)
        assert np.isclose(p, p_seq, rtol=0, atol=1e-12)
        # SeQUeNCe keeps DEJMPS's rotated output convention
        assert np.allclose(apply_frame(out, DEJMPS_FRAME), seq_to_aced(out_seq), rtol=0, atol=1e-12)


@pytest.mark.parametrize("g,eta", [(1.0, 1.0), (0.98, 0.99)])
def test_bbpssw_matches_sequence(g, eta):
    q = np.array([0.86, 0.03, 0.08, 0.03])
    a, b, ma, kept, meas = _setup(g, eta, q, q)
    prot = BBPSSW_BDS(a, "ep", ma[0], ma[1])
    prot.remote_node_name = "b"
    p_seq, out_seq = prot.purification_res()
    out, p = distill_round(q, 0, LocalNoise(pglob=1 - g * g, pm=1 - eta), twirl=True)
    assert np.isclose(p, p_seq, rtol=0, atol=1e-12)
    assert np.isclose(out[0], out_seq[0], rtol=0, atol=1e-12)


def test_every_frame_via_sequence_matches_aced():
    rng = np.random.default_rng(3)
    g, eta = 0.985, 0.99
    noise = LocalNoise(pglob=1 - g * g, pm=1 - eta)
    for _ in range(4):
        q = rng.dirichlet([12, 1, 2, 1])
        for f in range(6):
            a, b, ma, kept, meas = _setup(g, eta, q, q)
            prot = DEJMPS_BDS(a, "ep", ma[0], ma[1])
            prot.remote_node_name = "b"
            p_s, out_s = frame_round_via_sequence(prot, kept, meas, f)
            out, p = distill_round(q, f, noise)
            assert np.isclose(p, p_s, rtol=0, atol=1e-12)
            assert np.allclose(out, seq_to_aced(out_s), rtol=0, atol=1e-12)
            # states restored
            assert np.allclose(seq_to_aced(a.timeline.quantum_manager.get(kept[0]).state), q)
