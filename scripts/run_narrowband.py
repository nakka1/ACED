"""Case study: a narrowband memory platform (memories emit or store MHz-linewidth photons).

PMD dephasing is negligible here. The link error has three parts:
  * a coherent polarization (state-of-polarization) rotation that drifts (the scenario's axis and angle,
    slow drift, jumps or a diurnal cycle), which is compensated by a local unitary, either
      - "reference": set from classical reference light at the end of the previous epoch (one-epoch lag,
        residual rotation error of REF_ERR rad about a random axis; costs no pairs; the usual practice), or
      - "tomo": estimated from nine-setting tomography on COMP_PAIRS heralded pairs per epoch (exponential
        forgetting FORGET; the pairs are lost), or
      - "ideal": the Kabsch optimum of the current channel (upper bound);
  * source depolarization (3 lambda / 4 = 0.03);
  * dephasing of the stored pairs while they wait for their partners, p_z = [1 - exp(-2 w_t / T2)] / 2, where the
    mean waiting time w_t / T2 follows an Ornstein-Uhlenbeck process (mean 0.03, sd 0.01, correlation time
    50 epochs): its strength drifts with the link's success probability, its axis is fixed.
The device is the NISQ device plus dephasing of the kept pair after each round (p_mem = 0.005), which the
controllers know from local calibration. Epochs have N = 64 pairs. Targets F* = 0.95 and 0.97.
Seeds 400-411 (never used before). Goodput counts every pair, including those used for compensation.
Revision 5: the compensation now acts before storage (the memory dephasing keeps its fixed axis), all four
drifting scenarios are used, and each (scenario, seed) has its own link randomness.
Results -> results/narrowband.json
"""
from __future__ import annotations

import json
import sys
import time
from dataclasses import replace
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).parent))

from aced.compensation import M_dephasing_z, M_depolarizing, TomoCompensator, populations, rot  # noqa: E402
from aced.link import SCENARIOS  # noqa: E402
from aced.planner import Action  # noqa: E402
from aced.policies import Policy, PolicyConfig  # noqa: E402
from aced.sim import simulate, violation_stats  # noqa: E402
from run_paper_benchmark import NISQ, zoo  # noqa: E402

N = 64
ALL_SCEN = ("slow_drift", "fast_drift", "jumps", "diurnal")
SCEN = ALL_SCEN
SEEDS = range(400, 412)
TARGETS = (0.95, 0.97)
DEVICE = replace(NISQ, pmem=0.005)
COMP_PAIRS, COMP_EVERY, FORGET = 9, 1, 0.95
REF_ERR = 0.1
D = next(iter(zoo()["DEJMPS R=2"].fixed_action.frames))


def wait_process(seed, T):
    rng = np.random.default_rng(10_000 + seed)
    w, out, tau, mu, sd = 0.03, [], 50.0, 0.03, 0.01
    for _ in range(T):
        w += -(w - mu) / tau + sd * np.sqrt(2 / tau) * rng.normal()
        out.append(max(w, 0.002))
    return np.array(out)


def link_seed(scen, seed):
    """Independent link randomness per (scenario, seed): the scenarios' generators are seeded only by the seed,
    so equal seeds would otherwise share their random draws across scenarios."""
    return 100_000 * (1 + ALL_SCEN.index(scen)) + seed


def link_states(scen, seed, comp):
    """Populations of the stored pairs, epoch by epoch. The compensating unitary acts on the photon after the
    fibre and before storage, so the memory dephasing keeps its fixed axis:
        M = D_z(p_z) . Dep(lam) . R_comp . Rot(n_t, alpha_t)."""
    sc = SCENARIOS[scen]
    ls = link_seed(scen, seed)
    _, par = sc.generate_physical(ls)
    w = wait_process(ls, len(par))
    rng = np.random.default_rng(20_000 + ls)
    tc = TomoCompensator(forget=FORGET, m_ro=2 * DEVICE.pm * (1 - DEVICE.pm), rng=rng)
    q = np.empty((len(par), 4))
    R = np.eye(3)
    for t, (p, wt) in enumerate(zip(par, w)):
        pz = 0.5 * (1 - np.exp(-2 * wt))
        Mrot = rot(p["n"], p["alpha"])
        store = M_dephasing_z(pz) @ M_depolarizing(p["lam"])
        if comp == "none":
            q[t] = populations(store @ Mrot)
        elif comp == "reference":
            q[t] = populations(store @ R @ Mrot)
            k = rng.normal(size=3)
            R = rot(k, REF_ERR * rng.normal()) @ rot(p["n"], -p["alpha"])  # next epoch uses today's SOP
        elif comp == "ideal":
            q[t] = populations(store @ rot(p["n"], -p["alpha"]) @ Mrot)
        else:
            # tomography on stored heralded pairs sees the whole uncorrected channel; the correction is applied
            # to the photon before storage
            q[t] = populations(store @ tc.R @ Mrot)
            if t % COMP_EVERY == 0:
                tc.measure(store @ Mrot, COMP_PAIRS)
    overhead = COMP_PAIRS / COMP_EVERY if comp == "tomo" else 0.0
    return q, overhead


def configs():
    A = dict(kind="adaptive", use_heralds=True, planner="chance")
    z = zoo()
    return {
        "Oracle": z["Oracle"],
        "ACED": z["ACED"],
        "ACED-deploy": z["ACED-deploy"],
        "Tomography (3 pairs) + heralds": PolicyConfig("th", tomo_frac=3 / N, **A),
        "Depth rule (tomography 3 pairs)": replace(z["Depth rule (tomography 2%)"], tomo_frac=3 / N),
        "DEJMPS R=1": PolicyConfig("d1", "fixed", fixed_action=Action((D,))),
        "DEJMPS R=2": z["DEJMPS R=2"],
        "DEJMPS R=3": z["DEJMPS R=3"],
    }


def one(task):
    scen, seed, Ft, comp, pname = task
    q, over = link_states(scen, seed, comp)
    n_prod = int(round(N - over))
    rng = np.random.default_rng(1000 * seed + 17)
    pol = Policy(configs()[pname], DEVICE, Ft, rng)
    r = simulate(pol, q, DEVICE, Ft, n_prod, rng)
    scale = n_prod / N
    return {"scenario": scen, "seed": seed, "F_target": Ft, "comp": comp, "policy": pname,
            "goodput": float(r["goodput"].mean() * scale), "violation": float(r["violation"].mean()),
            "abstain": float(r["abstain"].mean()), "depth": float(r["depth"].mean()),
            "F_raw": float(q[:, 0].mean()), "overhead": float(r["overhead"].mean() * scale + over / N),
            **violation_stats(r)}


if __name__ == "__main__":
    tasks = [(s, k, Ft, c, p) for Ft in TARGETS for s in SCEN for k in SEEDS for c in ("reference", "tomo")
             for p in configs()]
    tasks += [(s, k, Ft, c, p) for Ft in TARGETS for s in SCEN for k in SEEDS for c in ("none", "ideal")
              for p in ("Oracle", "ACED")]
    tasks.sort(key=lambda t: t[4] in ("Oracle", "DEJMPS R=1", "DEJMPS R=2", "DEJMPS R=3"))
    out, t0 = [], time.time()
    dst = ROOT / "results" / "narrowband.json"
    with Pool(2) as pool:
        for i, r in enumerate(pool.imap_unordered(one, tasks, chunksize=2)):
            out.append(r)
            if (i + 1) % 100 == 0 or i + 1 == len(tasks):
                print(f"[narrowband] {i + 1}/{len(tasks)} {time.time() - t0:.0f}s", flush=True)
                dst.write_text(json.dumps(out))
