"""Compensation experiment: why not estimate the link unitary and undo it?

Link per epoch: a coherent rotation (share kappa of the error) and PMD-induced dephasing about an
independently drifting axis (share 1 - kappa), plus source depolarization and memory dephasing.
kappa = 1 reproduces the populations of the main benchmark link exactly; kappa = 0 is the
non-compensable reading of the same populations (see aced/compensation.py).

Compensation strategies (applied to all pairs of the epoch, before distillation)
  none        : no correction
  oracle      : Kabsch correction from the true channel
  tomo f      : Kabsch correction from nine-setting tomography on a fraction f of the pairs,
                exponentially forgotten (factor chosen on tuning seeds 100-103)
Distillation on the remaining pairs: Oracle, ACED, DEJMPS R=2, raw delivery (R=0).
Goodput is normalized by all pairs, including those sacrificed for compensation.
Results -> results/compensation.json
Usage: python scripts/run_compensation.py [tune]
"""
from __future__ import annotations

import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).parent))

from aced.compensation import TomoCompensator, best_rotation, link_M, populations  # noqa: E402
from aced.link import SCENARIOS  # noqa: E402
from aced.planner import Action  # noqa: E402
from aced.policies import Policy, PolicyConfig  # noqa: E402
from aced.sim import simulate  # noqa: E402
from run_paper_benchmark import F_TARGET, NISQ, zoo  # noqa: E402

N = 256
KAPPAS = (1.0, 0.5, 0.0)
SCEN = ("slow_drift", "fast_drift", "jumps", "diurnal")
COMPS = ("none", "oracle", "tomo 5%", "tomo 10%")
POLS = ("Oracle", "ACED", "DEJMPS R=2", "Raw (R=0)")
FORGET = 0.95         # chosen on tuning seeds 100-103 (results/compensation_tune.json)


def channel_sequence(scen, seed, kappa):
    sc = SCENARIOS[scen]
    _, par = sc.generate_physical(seed)
    _, par2 = sc.generate_physical(seed + 5000)          # independent PMD axis
    Ms = []
    for p, p2 in zip(par, par2):
        s = np.sin(p["alpha"] / 2) ** 2
        a_coh = 2 * np.arcsin(np.sqrt(kappa * s)) if kappa > 0 else 0.0
        Ms.append(link_M(a_coh, p["n"], (1 - kappa) * s, p2["n"], p["lam"], p["pz"]))
    return Ms


def compensated_states(Ms, comp, rng, forget=FORGET):
    """Return (q_true (T,4) after correction, pairs sacrificed per epoch)."""
    T = len(Ms)
    q = np.empty((T, 4))
    if comp == "none":
        return np.array([populations(M) for M in Ms]), 0
    if comp == "oracle":
        return np.array([populations(best_rotation(M) @ M) for M in Ms]), 0
    frac = float(comp.split()[1].rstrip("%")) / 100
    n_c = int(round(frac * N / 9)) * 9
    tc = TomoCompensator(forget=forget, m_ro=2 * NISQ.pm * (1 - NISQ.pm), rng=rng)
    for t, M in enumerate(Ms):
        q[t] = populations(tc.R @ M)      # correction from epochs < t
        tc.measure(M, n_c)
    return q, n_c


def policy_cfg(name):
    if name == "Raw (R=0)":
        return PolicyConfig("raw", "fixed", fixed_action=Action(()))
    return zoo()[name]


def one(task):
    scen, seed, kappa, comp, pname, forget = task
    rng_c = np.random.default_rng(10_000 + 97 * seed)
    q, n_c = compensated_states(channel_sequence(scen, seed, kappa), comp, rng_c, forget)
    rng = np.random.default_rng(1000 * seed + 17)
    pol = Policy(policy_cfg(pname), NISQ, F_TARGET, rng)
    t0 = time.time()
    r = simulate(pol, q, NISQ, F_TARGET, N - n_c, rng)
    scale = (N - n_c) / N
    return {"scenario": scen, "seed": seed, "kappa": kappa, "comp": comp, "policy": pname, "forget": forget,
            "goodput": float(r["goodput"].mean() * scale), "violation": float(r["violation"].mean()),
            "F_raw": float(q[:, 0].mean()), "F_raw_min": float(q[:, 0].min()),
            "depth": float(r["depth"].mean()), "overhead": n_c / N, "runtime_s": time.time() - t0}


def main(tune=False, procs=2):
    if tune:
        tasks = [(s, seed, k, c, "Oracle", fg) for s in ("fast_drift", "jumps") for seed in range(100, 104)
                 for k in (1.0, 0.5) for c in ("tomo 5%", "tomo 10%") for fg in (0.5, 0.7, 0.8, 0.9, 0.95, 0.97, 0.98, 0.99)]
        dst = ROOT / "results" / "compensation_tune.json"
    else:
        tasks = [(s, seed, k, c, p, FORGET) for s in SCEN for seed in range(12) for k in KAPPAS
                 for c in COMPS for p in POLS]
        tasks.sort(key=lambda t: t[4] != "ACED")
        dst = ROOT / "results" / "compensation.json"
    out, t0 = [], time.time()
    with Pool(procs) as pool:
        for i, r in enumerate(pool.imap_unordered(one, tasks, chunksize=4)):
            out.append(r)
            if (i + 1) % 200 == 0 or i + 1 == len(tasks):
                print(f"[comp] {i + 1}/{len(tasks)} {time.time() - t0:.0f}s", flush=True)
                dst.write_text(json.dumps(out))


if __name__ == "__main__":
    main(tune=len(sys.argv) > 1 and sys.argv[1] == "tune")
