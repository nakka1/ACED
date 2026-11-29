"""ACED herald experiment on IBM Quantum hardware (run on YOUR computer).

The token is never written by this script: it uses the account you already saved
with QiskitRuntimeService.save_account(...) (~/.qiskit/qiskit-ibm.json) or the
QISKIT_IBM_TOKEN environment variable.

What it runs (one job, ~2-4 min of QPU time with the defaults):
  * 96 herald circuits: 16 Pauli error patterns (e1, e2) x 6 bilocal frames.
    Classical bits c0,c1 = Z readout of the sacrificed pair (herald);
    c2,c3 = Bell-basis readout of the kept pair.
  * 4 Bell-measurement calibration circuits (prepare each Bell state, measure),
    used to correct the output-fidelity estimate for readout/measurement errors.
  * with --controls: 16 control circuits with the same preparation and read-out as the herald
    circuits but without the round (isolates preparation and measurement noise).
Bell-diagonal inputs are realised by Pauli sampling, so any input state can be
analysed later by re-weighting the 16 patterns -- no extra QPU time.

Usage
  pip install "qiskit>=2" "qiskit-ibm-runtime>=0.40" numpy
  python hardware/run_ibm_hardware.py --backend ibm_torino --shots 4096
  python hardware/run_ibm_hardware.py --dry-run          # same code path on FakeTorino (no account needed)
Revision controls (same layout as the first ibm_fez run, so runs are comparable across days):
  python hardware/run_ibm_hardware.py --backend ibm_fez --controls --layout <q0,q1,q2,q3>
  python hardware/run_ibm_hardware.py --backend ibm_fez --controls --layout <q0,q1,q2,q3> --no-twirling
  (repeat the first command on another day)
  python hardware/compare_runs.py results/ibm_hw_ibm_fez_*.json
Output: results/ibm_hw_<backend>_<UTC timestamp>.json  (raw counts + layout + calibration snapshot)
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
from itertools import product
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from qiskit import QuantumCircuit, transpile  # noqa: E402

from aced.bell import LABELS  # noqa: E402
from aced.circuits import control_circuit, herald_circuit  # noqa: E402


def bell_calibration_circuit(label: str) -> QuantumCircuit:
    """Prepare the Bell state with Pauli `label` on Alice (qubit 0) and measure it in the Bell basis."""
    qc = QuantumCircuit(4, 4)
    qc.h(0)
    qc.cx(0, 1)
    if label == "X":
        qc.x(0)
    elif label == "Z":
        qc.z(0)
    elif label == "Y":
        qc.y(0)
    qc.cx(0, 1)
    qc.h(0)
    qc.measure(0, 2)
    qc.measure(1, 3)
    return qc


def pick_layout(backend, circuits):
    """Let the transpiler choose (VF2/Sabre, optimisation level 3) over a few seeds and keep
    the layout with the fewest two-qubit gates; report the calibration of those qubits."""
    best = None
    for seed in range(8):
        tc = transpile(circuits[0], backend, optimization_level=3, seed_transpiler=seed)
        n2q = sum(1 for i in tc.data if i.operation.num_qubits == 2)
        lay = tc.layout.initial_index_layout()[:4]
        if best is None or n2q < best[0]:
            best = (n2q, lay, seed)
    return best[1], best[2]


def calibration_snapshot(backend, layout):
    t = backend.target
    op2 = next((o for o in ("cz", "ecr", "cx") if o in t.operation_names), None)
    snap = {"two_qubit_gate": op2, "edges": {}, "readout": {}, "sx": {}}
    for e in (t[op2] or {}):
        if set(e) <= set(layout) and t[op2][e] is not None:
            snap["edges"][str(e)] = t[op2][e].error
    for q in layout:
        m = t["measure"][(q,)]
        s = t["sx"][(q,)] if "sx" in t.operation_names else None
        snap["readout"][str(q)] = m.error if m else None
        snap["sx"][str(q)] = s.error if s else None
    return snap


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default=None, help="e.g. ibm_torino; default: least busy")
    ap.add_argument("--shots", type=int, default=4096)
    ap.add_argument("--no-twirling", action="store_true", help="disable gate/measurement twirling")
    ap.add_argument("--no-dd", action="store_true", help="disable dynamical decoupling")
    ap.add_argument("--dry-run", action="store_true", help="FakeTorino + local Aer, no account")
    ap.add_argument("--controls", action="store_true", help="add 16 no-round control circuits")
    ap.add_argument("--layout", default="", help="comma-separated physical qubits (q0,q1,q2,q3); default: search")
    a = ap.parse_args()

    keys = [(e1, e2, f) for e1, e2 in product(LABELS, repeat=2) for f in range(6)]
    circs = [herald_circuit(e1, e2, f, measure_output=True) for e1, e2, f in keys]
    cal_keys = list(LABELS)
    cal = [bell_calibration_circuit(l) for l in cal_keys]
    ctrl_keys = [(e1, e2) for e1, e2 in product(LABELS, repeat=2)] if a.controls else []
    ctrl = [control_circuit(e1, e2) for e1, e2 in ctrl_keys]

    if a.dry_run:
        from qiskit_ibm_runtime.fake_provider import FakeTorino
        backend = FakeTorino()
    else:
        from qiskit_ibm_runtime import QiskitRuntimeService
        tok = os.environ.get("QISKIT_IBM_TOKEN")
        service = QiskitRuntimeService(token=tok) if tok else QiskitRuntimeService()
        backend = service.backend(a.backend) if a.backend else service.least_busy(operational=True,
                                                                                   simulator=False)
    if a.layout:
        layout, seed = [int(x) for x in a.layout.split(",")], 0
    else:
        layout, seed = pick_layout(backend, circs)
    tcircs = transpile(circs + cal + ctrl, backend, optimization_level=3, initial_layout=layout,
                       seed_transpiler=seed)
    n2q = [sum(1 for i in c.data if i.operation.num_qubits == 2) for c in tcircs]
    print(f"backend={backend.name} layout={layout} mean 2q gates={sum(n2q[:96]) / 96:.1f}", flush=True)

    if a.dry_run:
        from qiskit_aer import AerSimulator
        sim = AerSimulator.from_backend(backend, seed_simulator=7)
        res = sim.run(tcircs, shots=a.shots).result()
        counts = [res.get_counts(i) for i in range(len(tcircs))]
        job_id = "dry-run"
    else:
        from qiskit_ibm_runtime import SamplerV2
        sampler = SamplerV2(mode=backend)
        if not a.no_twirling:
            sampler.options.twirling.enable_gates = True
            sampler.options.twirling.enable_measure = True
            sampler.options.twirling.num_randomizations = "auto"
        if not a.no_dd:
            sampler.options.dynamical_decoupling.enable = True
            sampler.options.dynamical_decoupling.sequence_type = "XpXm"
        job = sampler.run(tcircs, shots=a.shots)
        job_id = job.job_id()
        print(f"submitted job {job_id}; waiting...", flush=True)
        result = job.result()
        counts = [r.data.c.get_counts() for r in result]

    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = {"backend": backend.name, "job_id": job_id, "timestamp_utc": stamp, "shots": a.shots,
           "twirling": (not a.no_twirling) and not a.dry_run,
           "dynamical_decoupling": (not a.no_dd) and not a.dry_run,
           "layout": [int(x) for x in layout], "mean_2q_gates": sum(n2q[:96]) / 96,
           "calibration": calibration_snapshot(backend, layout),
           "herald": [{"e1": e1, "e2": e2, "frame": f, "counts": c} for (e1, e2, f), c in zip(keys, counts[:96])],
           "bell_cal": [{"label": l, "counts": c} for l, c in zip(cal_keys, counts[96:100])],
           "control": [{"e1": e1, "e2": e2, "counts": c} for (e1, e2), c in zip(ctrl_keys, counts[100:])]}
    path = ROOT / "results" / f"ibm_hw_{backend.name}_{stamp}.json"
    path.write_text(json.dumps(out))
    print(f"saved {path}")


if __name__ == "__main__":
    main()
