"""Multi-seed benchmark of ACED vs baselines (NISQ regime).

Experiments
  main     : 5 drift scenarios x 12 policies x SEEDS seeds, N=256 pairs/epoch, F*=0.95
  main_extra: the self-calibrating ACED variant on the same grid
  budget   : pairs per epoch N in {64..2048} (information per drift time)
  target   : fidelity target F* in {0.93, 0.95, 0.97}
  mismatch : true CNOT error = {0.5,1,1.5,2} x the value the policies believe

Usage: python scripts/run_benchmark.py [all|main,main_extra,budget,target,mismatch] [--seeds S] [--procs P]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import replace
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from aced.bell import DEJMPS_FRAME, LocalNoise  # noqa: E402
from aced.link import SCENARIOS  # noqa: E402
from aced.planner import Action  # noqa: E402
from aced.policies import Policy, PolicyConfig  # noqa: E402
from aced.sim import simulate  # noqa: E402

NISQ = LocalNoise(p1=1e-3, p2=1e-2, pm=1e-2, pmem=0.0)
F_TARGET = 0.95
N_PAIRS = 256


def policy_zoo():
    D = DEJMPS_FRAME
    return {
        "Oracle (full)": PolicyConfig("Oracle (full)", "oracle"),
        "Oracle (DEJMPS depth)": PolicyConfig("Oracle (DEJMPS depth)", "oracle", space="dejmps"),
        "Static calibration": PolicyConfig("Static calibration", "static"),
        "DEJMPS R=2": PolicyConfig("DEJMPS R=2", "fixed", fixed_action=Action((D, 0))),
        "DEJMPS R=3": PolicyConfig("DEJMPS R=3", "fixed", fixed_action=Action((D, 0, D))),
        "BBPSSW R=3": PolicyConfig("BBPSSW R=3", "fixed", fixed_action=Action((0, 0, 0), twirl=True)),
        "Tomography 10% (full)": PolicyConfig("Tomography 10% (full)", "adaptive", tomo_frac=0.1,
                                              planner="chance"),
        "Tomography 10% (DEJMPS depth)": PolicyConfig("Tomography 10% (DEJMPS depth)", "adaptive",
                                                      space="dejmps", tomo_frac=0.1, planner="chance"),
        "Distimation probes 10%": PolicyConfig("Distimation probes 10%", "adaptive", probe_frac=0.1,
                                               planner="chance"),
        "ACED depth-only": PolicyConfig("ACED depth-only", "adaptive", space="dejmps",
                                        use_heralds=True, planner="chance"),
        "ACED risk-neutral": PolicyConfig("ACED risk-neutral", "adaptive", use_heralds=True,
                                          planner="bayes"),
        "ACED": PolicyConfig("ACED", "adaptive", use_heralds=True, planner="chance"),
        "ACED self-calibrating": PolicyConfig("ACED self-calibrating", "adaptive", use_heralds=True,
                                              planner="chance", device_range=2.5),
        "Tomography 10% (full) + device prior": PolicyConfig(
            "Tomography 10% (full) + device prior", "adaptive", tomo_frac=0.1, planner="chance",
            device_range=2.5),
    }


def run_one(task):
    exp, scen, seed, pname, N, F_t, noise_true, noise_belief, keep_series = task
    cfg = policy_zoo()[pname]
    q_true = SCENARIOS[scen].generate(seed)
    rng = np.random.default_rng(1000 * seed + 17)
    belief = noise_true if cfg.kind in ("oracle", "static", "fixed") else noise_belief
    pol = Policy(cfg, belief, F_t, rng)
    t0 = time.time()
    r = simulate(pol, q_true, noise_true, F_t, N, rng)
    out = {"exp": exp, "scenario": scen, "seed": seed, "policy": pname, "N": N, "F_target": F_t,
           "p2_true": noise_true.p2, "p2_belief": noise_belief.p2,
           "goodput": float(r["goodput"].mean()), "violation": float(r["violation"].mean()),
           "F_out": float(r["F_out"].mean()), "depth": float(r["depth"].mean()),
           "overhead": float(r["overhead"].mean()),
           "est_err": float(np.nanmean(r["est_err"][20:])) if pol.pf is not None else None,
           "runtime_s": time.time() - t0}
    if keep_series:
        out["series"] = {k: r[k].round(5).tolist() for k in ("goodput", "F_out", "depth", "est_err")}
        out["series"]["q_true"] = q_true.round(5).tolist()
    return out


MAIN_POLICIES = ["Oracle (full)", "Oracle (DEJMPS depth)", "Static calibration", "DEJMPS R=2", "DEJMPS R=3",
                 "BBPSSW R=3", "Tomography 10% (full)", "Tomography 10% (DEJMPS depth)",
                 "Distimation probes 10%", "ACED depth-only", "ACED risk-neutral", "ACED"]


def tasks_main(seeds):
    return [("main", s, seed, p, N_PAIRS, F_TARGET, NISQ, NISQ, seed == 0)
            for s in SCENARIOS for seed in range(seeds) for p in MAIN_POLICIES]


def tasks_main_extra(seeds):
    return [("main", s, seed, "ACED self-calibrating", N_PAIRS, F_TARGET, NISQ, NISQ, seed == 0)
            for s in SCENARIOS for seed in range(seeds)]


def tasks_budget(seeds):
    pols = ["Oracle (full)", "ACED", "Tomography 10% (full)", "Distimation probes 10%"]
    return [("budget", s, seed, p, N, F_TARGET, NISQ, NISQ, False)
            for s in ("fast_drift", "diurnal") for N in (64, 128, 256, 512, 1024, 2048)
            for seed in range(seeds) for p in pols]


def tasks_target(seeds):
    pols = ["Oracle (full)", "Oracle (DEJMPS depth)", "ACED", "Tomography 10% (full)",
            "Tomography 10% (DEJMPS depth)"]
    return [("target", s, seed, p, N_PAIRS, Ft, NISQ, NISQ, False)
            for s in ("jumps", "slow_drift") for Ft in (0.93, 0.95, 0.97)
            for seed in range(seeds) for p in pols]


def tasks_mismatch(seeds):
    pols = ["Oracle (full)", "ACED", "ACED self-calibrating", "Tomography 10% (full)",
            "Tomography 10% (full) + device prior"]
    out = []
    for k in (0.5, 1.0, 1.5, 2.0):
        true = replace(NISQ, p2=NISQ.p2 * k)
        out += [("mismatch", "jumps", seed, p, N_PAIRS, F_TARGET, true, NISQ, False)
                for seed in range(seeds) for p in pols]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("which", nargs="?", default="all")
    ap.add_argument("--seeds", type=int, default=8)
    ap.add_argument("--procs", type=int, default=2)
    a = ap.parse_args()
    exps = ["main", "main_extra", "budget", "target", "mismatch"] if a.which == "all" else a.which.split(",")
    for e in exps:
        seeds = a.seeds if e.startswith("main") else max(3, a.seeds // 2)
        tasks = {"main": tasks_main, "main_extra": tasks_main_extra, "budget": tasks_budget,
                 "target": tasks_target, "mismatch": tasks_mismatch}[e](seeds)
        # expensive tasks first for better load balance
        tasks.sort(key=lambda t: policy_zoo()[t[3]].kind != "adaptive")
        t0 = time.time()
        res = []
        with Pool(a.procs) as pool:
            for i, r in enumerate(pool.imap_unordered(run_one, tasks, chunksize=1)):
                res.append(r)
                if (i + 1) % 20 == 0 or i + 1 == len(tasks):
                    print(f"[{e}] {i + 1}/{len(tasks)}  {time.time() - t0:.0f}s", flush=True)
        (ROOT / "results" / f"bench_{e}.json").write_text(json.dumps(res))
        print(f"[{e}] done in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
