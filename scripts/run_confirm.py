"""Pre-specified confirmation (see paper/ANALYSIS_PLAN.md).  Nothing here may be tuned after the first run.

Seeds 200-211 have never been used for design, tuning or reporting.
  main   : stress and realistic links (slow drift, fast drift, jumps, diurnal) x F* in {0.95, 0.97};
           policies Oracle, ACED, ACED-deploy, Tomography 2% + heralds, Depth rule, DEJMPS R=2, DEJMPS R=3.
  robust : device mismatch (x0.5, x1.5, hardware_like, hardware_frames, pair_corr_0.02), stress at 0.95 and
           realistic at 0.97 (fast drift, jumps); policies Oracle (true device), ACED, ACED-deploy, Depth rule.
  stack  : the full deployment stack. Link with half of the error coherent (kappa = 0.5, compensated by
           tomography on 10% of the pairs, as in the compensation experiment), device hardware_frames
           (frame-dependent gate noise and kept-pair dephasing), F* = 0.95; controllers ACED, ACED-deploy,
           ACED-deploy with local calibration of the kept-pair noise, ACED-deploy with an exact calibration of
           the whole device (kept-pair and frame-wise terms), Depth rule, Oracle (true device).
Results -> results/confirm_{part}.json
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

from aced.link import ALL_SCENARIOS  # noqa: E402
from aced.policies import Policy, PolicyConfig  # noqa: E402
from aced.sim import simulate, violation_stats  # noqa: E402
from run_compensation import channel_sequence, compensated_states  # noqa: E402
from run_paper_benchmark import NISQ, zoo  # noqa: E402
from run_robustness import TRUTH  # noqa: E402

SEEDS = range(200, 212)
N = 256
SCEN = ("slow_drift", "fast_drift", "jumps", "diurnal")
MAIN_POLS = ("Oracle", "ACED", "ACED-deploy", "Tomography 2% + heralds", "Depth rule (tomography 2%)",
             "DEJMPS R=2", "DEJMPS R=3")
ROB_POLS = ("Oracle (true device)", "ACED", "ACED-deploy", "Depth rule (tomography 2%)")
PERTS = ("device_x0.5", "device_x1.5", "hardware_like", "hardware_frames", "pair_corr_0.02")
STACK_POLS = ("Oracle (true device)", "ACED", "ACED-deploy", "ACED-deploy + kept-pair calibration",
              "ACED-deploy + full device calibration", "Depth rule (tomography 2%)")


def cfg(name):
    z = zoo()
    if name == "Tomography 2% + heralds":
        return PolicyConfig("th2", "adaptive", tomo_frac=6 / N, use_heralds=True, planner="chance")
    if name == "Oracle (true device)":
        return z["Oracle"]
    if name in ("ACED-deploy + kept-pair calibration", "ACED-deploy + full device calibration"):
        return z["ACED-deploy"]
    return z[name]


def run(q, truth, model, Ft, pname, seed, n=N):
    rng = np.random.default_rng(1000 * seed + 17)
    pol = Policy(cfg(pname), model, Ft, rng)
    r = simulate(pol, q, truth, Ft, n, rng)
    return {"goodput": float(r["goodput"].mean()), "violation": float(r["violation"].mean()),
            "abstain": float(r["abstain"].mean()), "depth": float(r["depth"].mean()),
            "shortfall_mean": float(np.mean(np.maximum(Ft - r["F_out"], 0)[r["violation"] > 0]))
            if (r["violation"] > 0).any() and "F_out" in r else float("nan"), **violation_stats(r)}


def one(task):
    part = task[0]
    if part == "main":
        _, regime, sc, Ft, seed, pname = task
        name = sc + ("_real" if regime == "realistic" else "")
        q = ALL_SCENARIOS[name].generate(seed)
        rec = run(q, NISQ, NISQ, Ft, pname, seed)
        return {"regime": regime, "scenario": sc, "F_target": Ft, "seed": seed, "policy": pname, **rec}
    if part == "robust":
        _, pert, regime, sc, Ft, seed, pname = task
        name = sc + ("_real" if regime == "realistic" else "")
        q = ALL_SCENARIOS[name].generate(seed)
        truth = TRUTH[pert]
        model = truth if pname == "Oracle (true device)" else NISQ
        rec = run(q, truth, model, Ft, pname, seed)
        return {"perturbation": pert, "regime": regime, "scenario": sc, "F_target": Ft, "seed": seed,
                "policy": pname, **rec}
    _, sc, seed, pname = task
    truth = TRUTH["hardware_frames"]
    rng_c = np.random.default_rng(10_000 + 97 * seed)
    q, n_c = compensated_states(channel_sequence(sc, seed, 0.5), "tomo 10%", rng_c)
    model = NISQ
    if pname in ("Oracle (true device)", "ACED-deploy + full device calibration"):
        model = truth
    elif pname == "ACED-deploy + kept-pair calibration":
        model = replace(NISQ, pmem=truth.pmem)
    rec = run(q, truth, model, 0.95, pname, seed, N - n_c)
    rec["goodput"] *= (N - n_c) / N
    return {"scenario": sc, "seed": seed, "policy": pname, "overhead": n_c / N, **rec}


def tasks(part):
    if part == "main":
        return [("main", rg, s, Ft, k, p) for rg in ("stress", "realistic") for s in SCEN for Ft in (0.95, 0.97)
                for k in SEEDS for p in MAIN_POLS]
    if part == "robust":
        return [("robust", pe, rg, s, Ft, k, p) for pe in PERTS for rg, Ft in (("stress", 0.95), ("realistic", 0.97))
                for s in ("fast_drift", "jumps") for k in SEEDS for p in ROB_POLS]
    return [("stack", s, k, p) for s in SCEN for k in SEEDS for p in STACK_POLS]


if __name__ == "__main__":
    part = sys.argv[1]
    dst = ROOT / "results" / f"confirm_{part}.json"
    todo = tasks(part)
    todo.sort(key=lambda t: "DEJMPS" in t[-1] or "Oracle" in t[-1])
    out, t0 = [], time.time()
    with Pool(2) as pool:
        for i, r in enumerate(pool.imap_unordered(one, todo, chunksize=2)):
            out.append(r)
            if (i + 1) % 50 == 0 or i + 1 == len(todo):
                print(f"[confirm {part}] {i + 1}/{len(todo)} {time.time() - t0:.0f}s", flush=True)
                dst.write_text(json.dumps(out))
