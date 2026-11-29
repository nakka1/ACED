"""Realistic PMD regime (equivalent PMD error 0.0075 instead of the 0.09 stress case).

A. Benchmark: four drifting scenarios with realistic PMD, held-out seeds 100-111, targets F* = 0.95, 0.97,
   0.98, main controllers and baselines -> results/realistic.json
B. Robustness at F* = 0.97: device errors x1.5, hardware-like device, correlated pairs (c = 0.02); fast-drift and
   jump scenarios with realistic PMD, seeds 100-111 -> results/realistic_robust.json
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

import run_paper_benchmark as rb  # noqa: E402
import run_robustness as rr  # noqa: E402
from aced.link import REALISTIC  # noqa: E402
from aced.policies import Policy  # noqa: E402
from aced.sim import simulate, violation_stats  # noqa: E402

SCEN = ("slow_drift_real", "fast_drift_real", "jumps_real", "diurnal_real")
SEEDS = range(100, 112)
TARGETS = (0.95, 0.97, 0.98)
POLS = [("Oracle", "Oracle", None), ("Oracle (DEJMPS frames)", "Oracle (DEJMPS frames)", None),
        ("ACED", "ACED", None), ("ACED (device-aware)", "ACED (device-aware)", None),
        ("ACED robust (abstention + LCB z=1)", "ACED robust (abstention + LCB z=1)", None),
        ("ACED: DEJMPS frames only", "ACED: DEJMPS frames only", None),
        ("Tomography 10% + heralds", "Tomography 10% + heralds", None),
        ("Tomo+heralds 6 pairs", "Tomography 10% + heralds", {"tomo_frac": 6 / 256}),
        ("Tomography 10%", "Tomography 10%", None), ("Distimation in-band (W=21)", "Distimation in-band (W=21)", None),
        ("DEJMPS R=2", "DEJMPS R=2", None), ("DEJMPS R=3", "DEJMPS R=3", None)]


def bench_one(task):
    label, base, over, scen, seed, Ft = task
    rb.F_TARGET = Ft
    r = rb.run(("realistic", scen, seed, base, dict(over) if over else None, 256))
    r.update({"config": label, "F_target": Ft})
    for k in ("p_ok", "ok", "series", "shortfall"):
        r.pop(k, None)
    return r


RPOLS = ["Oracle (true model)", "ACED", "ACED (device-aware)", "ACED + certification 5%", "ACED robust, device-aware",
         "Tomography 10% + heralds", "DEJMPS R=3"]
RPERT = ("device_x1.5", "hardware_like", "pair_corr_0.02")
FT_ROB = 0.97


def robust_one(task):
    pert, seed, pname = task
    truth = rr.TRUTH[pert]
    rows = []
    for fam in ("fast_drift_real", "jumps_real"):
        q = REALISTIC[fam].generate(seed)
        rng = np.random.default_rng(1000 * seed + 17)
        model = truth if pname == "Oracle (true model)" else rb.NISQ
        pol = Policy(rr.policy_cfg(pname), model, FT_ROB, rng)
        r = simulate(pol, q, truth, FT_ROB, 256, rng)
        rows.append({"perturbation": pert, "family": fam, "seed": seed, "policy": pname, "F_target": FT_ROB,
                     "goodput": float(r["goodput"].mean()), "violation": float(r["violation"].mean()),
                     "abstain": float(r["abstain"].mean()), **violation_stats(r)})
    return rows


def run(tasks, fn, dst, tag, flat=False):
    out, t0 = [], time.time()
    with Pool(2) as pool:
        for i, r in enumerate(pool.imap_unordered(fn, tasks, chunksize=2)):
            out += r if flat else [r]
            if (i + 1) % 60 == 0 or i + 1 == len(tasks):
                print(f"[{tag}] {i + 1}/{len(tasks)} {time.time() - t0:.0f}s", flush=True)
                dst.write_text(json.dumps(out))


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "ab"
    if "a" in which:
        tasks = [(l, b, o, s, k, Ft) for Ft in TARGETS for (l, b, o) in POLS for s in SCEN for k in SEEDS]
        run(tasks, bench_one, ROOT / "results" / "realistic.json", "realistic")
    if "b" in which:
        tasks = [(p, k, q) for p in RPERT for k in SEEDS for q in RPOLS]
        run(tasks, robust_one, ROOT / "results" / "realistic_robust.json", "realistic-robust", flat=True)
    if "c" in which:          # rerun only the certifying policy (after a change to the certification) and merge
        dst = ROOT / "results" / "realistic_robust.json"
        old = [r for r in json.loads(dst.read_text()) if r["policy"] != "ACED + certification 5%"]
        tmp = ROOT / "results" / "realistic_robust_cert.json"
        run([(p, k, "ACED + certification 5%") for p in RPERT for k in SEEDS], robust_one, tmp, "realistic-cert",
            flat=True)
        dst.write_text(json.dumps(old + json.loads(tmp.read_text())))
        tmp.unlink()
