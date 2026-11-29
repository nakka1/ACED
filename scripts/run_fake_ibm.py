"""NISQ check: ACED herald model vs. a noisy IBM device model (FakeTorino).

Both "nodes" are emulated on one chip (standard for bilocal-protocol demos):
qubits A1,B1 (kept pair) and A2,B2 (sacrificed pair).  Bell-diagonal inputs are
realised by Pauli sampling: the 16 circuits (e1, e2) are run once and mixed with
weights q[e1] q[e2] for any q, so arbitrary input states cost no extra shots.

Steps
 1. run the 16 x 6 herald circuits on AerSimulator.from_backend(FakeTorino)
 2. fit an *effective* LocalNoise (p2_eff, pm_eff) on calibration states only
 3. predict herald success on held-out states: ideal model vs fitted model
 4. end-to-end: estimate a hidden link state from device heralds with the
    ACED particle filter (fitted model vs naive noiseless model)

Set IBM_BACKEND=<name> and QISKIT_IBM_TOKEN in the environment to run the same
circuits on real hardware (the token is only read from the environment).
"""
from __future__ import annotations

import json
import os
import sys
from itertools import product
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from qiskit import transpile  # noqa: E402
from qiskit_aer import AerSimulator  # noqa: E402

from aced.bell import LABELS, LocalNoise, distill_round, PERFECT  # noqa: E402
from aced.circuits import herald_circuit, herald_statistics  # noqa: E402
from aced.filter import ParticleFilter  # noqa: E402

SHOTS = int(os.environ.get("SHOTS", 8000))


def get_backend():
    name = os.environ.get("IBM_BACKEND")
    if name:
        from qiskit_ibm_runtime import QiskitRuntimeService
        service = QiskitRuntimeService(channel="ibm_quantum_platform",
                                       token=os.environ["QISKIT_IBM_TOKEN"])
        return service.backend(name), True
    from qiskit_ibm_runtime.fake_provider import FakeTorino
    return FakeTorino(), False


def run_all(backend, real: bool):
    keys = [(e1, e2, f) for e1, e2 in product(LABELS, repeat=2) for f in range(6)]
    circs = [herald_circuit(e1, e2, f, measure_output=True) for e1, e2, f in keys]
    first = transpile(circs[0], backend, optimization_level=3, seed_transpiler=11)
    layout = first.layout.initial_index_layout()[:4]
    tcircs = transpile(circs, backend, optimization_level=3, initial_layout=layout,
                       seed_transpiler=11)
    n2q = [sum(1 for i in c.data if i.operation.num_qubits == 2) for c in tcircs]
    if real:
        from qiskit_ibm_runtime import SamplerV2
        res = SamplerV2(mode=backend).run(tcircs, shots=SHOTS).result()
        counts = [r.data.c.get_counts() for r in res]
    else:
        sim = AerSimulator.from_backend(backend, seed_simulator=5)
        res = sim.run(tcircs, shots=SHOTS).result()
        counts = [res.get_counts(i) for i in range(len(tcircs))]
    by = {}
    for (e1, e2, f), c in zip(keys, counts):
        by.setdefault(f, {})[(e1, e2)] = c
    return by, layout, float(np.mean(n2q))


def measured(by, q, f):
    return herald_statistics(by[f], q)["p_succ"]


CAL_STATES = {
    "werner_0.90": [0.90, 0.1 / 3, 0.1 / 3, 0.1 / 3],
    "dephasing": [0.88, 0.01, 0.10, 0.01],
    "bitflip": [0.87, 0.10, 0.02, 0.01],
}
TEST_STATES = {
    "Y_dominant": [0.86, 0.02, 0.02, 0.10],
    "anisotropic": [0.84, 0.06, 0.08, 0.02],
    "high_F": [0.95, 0.02, 0.02, 0.01],
    "low_F": [0.75, 0.05, 0.15, 0.05],
}


def main():
    backend, real = get_backend()
    by, layout, n2q = run_all(backend, real)
    t = backend.target
    op2 = "cz" if "cz" in t.operation_names else ("ecr" if "ecr" in t.operation_names else "cx")
    rep = {"backend": backend.name, "layout": list(map(int, layout)), "shots": SHOTS,
           "mean_2q_gates_per_circuit": n2q,
           "cal_2q_error": [t[op2][e].error for e in t[op2] if set(e) <= set(layout) and t[op2][e]],
           "cal_readout": [t["measure"][(q,)].error for q in layout]}
    p1_dev = float(np.mean([t["sx"][(q,)].error for q in layout]))

    def model(q, f, p2, pm):
        return float(distill_round(np.array(q), f, LocalNoise(p1=p1_dev, p2=p2, pm=pm))[1])

    cal = [(q, f, measured(by, q, f)) for q in CAL_STATES.values() for f in range(6)]

    def loss(x):
        p2, pm = np.abs(x)
        return sum((model(q, f, p2, pm) - m) ** 2 for q, f, m in cal)

    fit = minimize(loss, x0=[0.02, 0.02], method="Nelder-Mead",
                   options={"xatol": 1e-6, "fatol": 1e-12})
    p2_eff, pm_eff = np.abs(fit.x)
    eff = LocalNoise(p1=p1_dev, p2=float(p2_eff), pm=float(pm_eff))
    rep["effective_noise"] = {"p1": p1_dev, "p2_eff": float(p2_eff), "pm_eff": float(pm_eff)}

    rows = []
    for name, q in {**CAL_STATES, **TEST_STATES}.items():
        for f in range(6):
            m = measured(by, q, f)
            rows.append({"state": name, "split": "cal" if name in CAL_STATES else "test",
                         "frame": f, "measured": m,
                         "ideal": float(distill_round(np.array(q), f, PERFECT)[1]),
                         "fitted": float(distill_round(np.array(q), f, eff)[1])})
    test = [r for r in rows if r["split"] == "test"]
    rep["rmse_test_ideal"] = float(np.sqrt(np.mean([(r["ideal"] - r["measured"]) ** 2 for r in test])))
    rep["rmse_test_fitted"] = float(np.sqrt(np.mean([(r["fitted"] - r["measured"]) ** 2 for r in test])))
    rep["rows"] = rows

    # --- end-to-end estimation of a hidden state from device heralds
    rng = np.random.default_rng(3)
    q_hidden = np.array(TEST_STATES["anisotropic"])
    n_att = 3000
    heralds = []
    for f in (0, 2, 1):          # Z-, X-, Y-undetected frames
        p = measured(by, q_hidden, f)
        heralds.append((f, n_att, int(rng.binomial(n_att, p))))
    est = {}
    for label, nz in (("fitted_noise_model", eff), ("noiseless_model", PERFECT)):
        pf = ParticleFilter(nz, n_particles=6000, step=1e-3, rejuvenate=0.0,
                            rng=np.random.default_rng(1))
        for _ in range(3):   # a few passes of the same evidence, split to keep ESS healthy
            pf.update_probes([(f, n // 3, s // 3) for f, n, s in heralds])
            pf.predict()
        m = pf.mean()
        est[label] = {"q_est": m.tolist(), "trace_distance": float(0.5 * np.abs(m - q_hidden).sum())}
    rep["estimation"] = {"q_hidden": q_hidden.tolist(), "attempts_per_frame": n_att, **est}

    out = ROOT / "results" / "fake_ibm.json"
    out.write_text(json.dumps(rep, indent=2))
    print(json.dumps({k: v for k, v in rep.items() if k != "rows"}, indent=2))


if __name__ == "__main__":
    main()
