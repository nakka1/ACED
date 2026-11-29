"""Fault-tolerant regime: raw-pair cost to reach a logical infidelity target."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from aced.ft import (cost_to_reach, fit_cost_exponent, log_growth_factor,  # noqa: E402
                     logical_noise, surface_code_pL, trajectory)

STATES = {
    "Z-biased": [0.90, 0.01, 0.08, 0.01],
    "X-biased": [0.90, 0.08, 0.01, 0.01],
    "Y-biased": [0.90, 0.01, 0.01, 0.08],
    "anisotropic": [0.88, 0.03, 0.07, 0.02],
    "Werner": [0.90, 0.1 / 3, 0.1 / 3, 0.1 / 3],
}
SCHEDULES = ("adaptive", "dejmps", "bbpssw")
TARGETS = (1e-4, 1e-6, 1e-8, 1e-10, 1e-12)
DISTANCES = (3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27)
RMAX = 12


def main():
    out = {"ideal": {}, "logical": {}, "assumptions": {
        "p_phys": 1e-3, "p_th": 1e-2, "A": 0.1,
        "local_noise": "p1=pL, p2=2pL (lattice-surgery CNOT), pm=pL, pmem=10pL per round",
        "memory_slots_per_node": "R+1 logical qubits (depth-first recurrence)",
        "qubits_per_logical": "2d^2-1"}}
    # 1. perfect local operations: asymptotic cost exponent
    for name, q in STATES.items():
        out["ideal"][name] = {}
        for sch in SCHEDULES:
            eps, cost = trajectory(q, sch, logical_noise(None), RMAX)
            out["ideal"][name][sch] = {
                "eps": eps.tolist(), "cost": cost.tolist(),
                "kappa": fit_cost_exponent(eps, cost),
                "log_growth": log_growth_factor(eps),
                "cost_to": {f"{t:.0e}": cost_to_reach(eps, cost, t) for t in TARGETS}}
    # 2. logical operations with distance d: floors and resources
    for name in ("anisotropic", "Y-biased", "Z-biased"):
        q = STATES[name]
        res = {}
        for sch in SCHEDULES:
            per_d = {}
            for d in DISTANCES:
                eps, cost = trajectory(q, sch, logical_noise(d), RMAX)
                per_d[d] = {"pL": surface_code_pL(d), "floor": float(eps.min()),
                            "cost_to": {f"{t:.0e}": cost_to_reach(eps, cost, t) for t in TARGETS}}
            # minimal-resource design per target: smallest d that reaches it
            design = {}
            for t in TARGETS:
                key = f"{t:.0e}"
                best = None
                for d in DISTANCES:
                    c, R = per_d[d]["cost_to"][key]
                    if np.isfinite(c):
                        qubits = (R + 1) * (2 * d * d - 1)
                        best = {"d": d, "rounds": R, "raw_pairs_per_output": c,
                                "physical_qubits_per_node": qubits}
                        break
                design[key] = best
            res[sch] = {"per_d": per_d, "design": design}
        out["logical"][name] = res
    (ROOT / "results" / "ft_analysis.json").write_text(json.dumps(out, indent=1, default=float))
    # console summary
    for name in STATES:
        print(name, {s: round(out["ideal"][name][s]["kappa"], 2) for s in SCHEDULES},
              {s: out["ideal"][name][s]["cost_to"]["1e-10"] for s in SCHEDULES})
    for name in out["logical"]:
        for sch in SCHEDULES:
            print(name, sch, {k: (v and (v["d"], v["rounds"], round(v["raw_pairs_per_output"], 1)))
                              for k, v in out["logical"][name][sch]["design"].items()})


if __name__ == "__main__":
    main()
