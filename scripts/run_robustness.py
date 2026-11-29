"""Robustness battery: the simulated truth departs from the controller's model.

Every controller keeps the nominal NISQ device model and the random-walk drift prior of the
paper; the truth changes as follows.

  device_x2        true p1, p2, pm twice the nominal values
  hardware_like    as measured on ibm_fez: dephasing before the frame rotation (frame-dependent
                   parity bias) and dephasing of the kept pair that heralds cannot see
  pair_corr        with prob. 0.1 the two inputs of a round carry the same Pauli error (bursts)
  fast_drift_x2    axis random walk twice as fast as the fastest benchmark scenario
  frequent_jumps   axis redrawn every 15 epochs on average (vs 80)
  heavy_tail       axis random walk with Student-t (nu = 1.5) steps

Reference for the goodput ratio: an oracle that knows the true state AND the true device.
Results -> results/robustness.json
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

from aced.bell import LocalNoise  # noqa: E402
from aced.link import SCENARIOS, _random_unit, raw_state  # noqa: E402
from aced.policies import Policy, PolicyConfig  # noqa: E402
from aced.sim import simulate, violation_stats  # noqa: E402
from run_paper_benchmark import F_TARGET, NISQ, zoo  # noqa: E402

TRUTH = {
    "device_x2": NISQ.scaled(2.0),
    "device_x1.5": NISQ.scaled(1.5),
    "device_x1.25": NISQ.scaled(1.25),
    "device_x0.5": NISQ.scaled(0.5),
    "pair_corr_0.02": replace(NISQ, pair_corr=0.02),
    "hardware_like": replace(NISQ, idle_z=0.008, pmem=0.015),
    "pair_corr": replace(NISQ, pair_corr=0.1),
    # frame-dependent gate noise reproducing the beta_f spread measured on ibm_fez (u = X, Z, Y)
    # plus the kept-pair dephasing that heralds cannot see
    "hardware_frames": replace(NISQ, p1_frame=(0.0028, 0.0, 0.0053), pmem=0.015),
}
KEPT_PAIR_CAL = {"kept-pair cal.": 1.0, "kept-pair cal. (-20%)": 0.8}   # local calibration of the kept-pair noise


def heavy_tail_link(seed, T=400, nu=1.5, scale=0.03):
    rng = np.random.default_rng(seed)
    n = _random_unit(rng)
    out = np.empty((T, 4))
    for t in range(T):
        v = n + scale * rng.standard_t(nu, size=3)
        n = v / np.linalg.norm(v)
        out[t] = raw_state(0.62, n, 0.04, 0.015)
    return out


def links(pert, seed):
    """Return list of (family, q_true) for a perturbation and seed."""
    if pert in TRUTH:
        return [(s, SCENARIOS[s].generate(seed)) for s in ("fast_drift", "jumps")]
    if pert == "fast_drift_x2":
        return [("fast_drift_x2", replace(SCENARIOS["fast_drift"], axis_step=0.2).generate(seed))]
    if pert == "frequent_jumps":
        return [("frequent_jumps", replace(SCENARIOS["jumps"], jump_rate=1 / 15).generate(seed))]
    if pert == "heavy_tail":
        return [("heavy_tail", heavy_tail_link(seed))]
    raise ValueError(pert)


POLS = ["Oracle (true model)", "Oracle", "ACED", "ACED (device-aware)", "ACED robust (abstention + LCB z=1)",
        "ACED robust, device-aware", "Tomography 10% + heralds", "DEJMPS R=3"]


def policy_cfg(name):
    if name == "Oracle (true model)":
        return PolicyConfig("otrue", "oracle")
    DA = dict(kind="adaptive", use_heralds=True, planner="chance", device_range=2.5)
    if name == "ACED dev.-aware, floor":
        return PolicyConfig("afl", extra={"device_floor": True}, **DA)
    if name == "ACED robust dev.-aware, floor":
        return PolicyConfig("arfl", extra={"device_floor": True, "abstain": True, "lcb_z": 1.0}, **DA)
    if name == "ACED dev.-aware + periodic tomography":
        return PolicyConfig("aper_j", extra={"tomo_every": 20, "tomo_burst": 0.10}, **DA)
    if name == "Tomography 10% + heralds, dev.-aware":
        return PolicyConfig("t10hj", tomo_frac=0.10, **DA)
    if name.startswith("ACED dev.-aware + certification") or name.startswith("ACED robust dev.-aware + certification"):
        ex = {"certify": 0.05}
        if "robust" in name:
            ex.update(abstain=True, lcb_z=1.0)
        return PolicyConfig("acert", extra=ex, **DA)
    if name == "ACED + certification 5%":
        return PolicyConfig("acert0", "adaptive", use_heralds=True, planner="chance", extra={"certify": 0.05})
    if name in ("ACED, calibrated device", "ACED, calibrated device (-20%)"):
        return PolicyConfig("acal", "adaptive", use_heralds=True, planner="chance")
    if name == "ACED dev.-aware + kept-pair cal.":
        return PolicyConfig("akp", **DA)
    if "frame-wise" in name:
        ex = {"frame_dev_max": 0.01}
        if "robust" in name:
            ex.update(abstain=True, lcb_z=1.0)
        return PolicyConfig("afw", extra=ex, **DA)
    if name == "ACED robust, device-aware":
        return PolicyConfig("arobj", "adaptive", use_heralds=True, planner="chance", device_range=2.5,
                            extra={"abstain": True, "lcb_z": 1.0})
    if name == "ACED + margin 0.015":
        return PolicyConfig("amarg", "adaptive", use_heralds=True, planner="chance", extra={"plan_margin": 0.015})
    if name == "ACED robust, device-aware + margin 0.015":
        return PolicyConfig("arobjm", "adaptive", use_heralds=True, planner="chance", device_range=2.5,
                            extra={"abstain": True, "lcb_z": 1.0, "plan_margin": 0.015})
    return zoo()[name]


def one(task):
    pert, seed, pname = task
    truth = TRUTH.get(pert, NISQ)
    rows = []
    for fam, q in links(pert, seed):
        rng = np.random.default_rng(1000 * seed + 17)
        model = truth if pname in ("Oracle (true model)", "ACED, calibrated device") else NISQ
        if pname == "ACED, calibrated device (-20%)":        # every invisible or frame-wise term 20% low
            model = replace(truth, pmem=0.8 * truth.pmem, idle_z=0.8 * truth.idle_z,
                            p1_frame=tuple(0.8 * x for x in truth.p1_frame))
        if "kept-pair cal." in pname:          # local calibration of the kept-pair noise (exact or biased)
            key = "kept-pair cal. (-20%)" if "(-20%)" in pname else "kept-pair cal."
            # local calibration covers the noise of stored pairs: dephasing of the kept pair after a round and
            # dephasing of the inputs while they wait (memory T2), both invisible or ambiguous to heralds
            model = replace(model, pmem=KEPT_PAIR_CAL[key] * truth.pmem, idle_z=KEPT_PAIR_CAL[key] * truth.idle_z)
        pol = Policy(policy_cfg(pname), model, F_TARGET, rng)
        t0 = time.time()
        r = simulate(pol, q, truth, F_TARGET, 256, rng)
        rows.append({"perturbation": pert, "family": fam, "seed": seed, "policy": pname,
                     "goodput": float(r["goodput"].mean()), "violation": float(r["violation"].mean()),
                     "abstain": float(r["abstain"].mean()), "depth": float(r["depth"].mean()),
                     **violation_stats(r),
                     "runtime_s": time.time() - t0})
    return rows


def main(seeds=12, procs=2, perts=None, pols=None, merge=False):
    perts = perts or ["device_x2", "hardware_like", "pair_corr", "fast_drift_x2", "frequent_jumps", "heavy_tail"]
    pols = pols or POLS
    tasks = []
    for pert in perts:
        ns = seeds if pert in TRUTH else 2 * seeds          # one family -> twice the seeds
        tasks += [(pert, s, p) for s in range(ns) for p in pols]
    tasks.sort(key=lambda t: "Oracle" in t[2] or "DEJMPS" in t[2])
    out, t0 = [], time.time()
    dst = ROOT / "results" / "robustness.json"
    old = json.loads(dst.read_text()) if merge and dst.exists() else []
    keyset = {(t[0], t[2]) for t in tasks}
    old = [r for r in old if (r["perturbation"], r["policy"]) not in keyset]
    with Pool(procs) as pool:
        for i, rows in enumerate(pool.imap_unordered(one, tasks, chunksize=1)):
            out += rows
            if (i + 1) % 40 == 0 or i + 1 == len(tasks):
                print(f"[robust] {i + 1}/{len(tasks)} {time.time() - t0:.0f}s", flush=True)
                dst.write_text(json.dumps(old + out))


REV2_DEVICE = ["ACED dev.-aware, floor", "ACED robust dev.-aware, floor", "ACED dev.-aware + periodic tomography",
               "Tomography 10% + heralds, dev.-aware", "ACED + certification 5%", "ACED dev.-aware + certification 5%"]
REV2_HW = ["ACED dev.-aware, frame-wise", "ACED dev.-aware, frame-wise + kept-pair cal.",
           "ACED dev.-aware, frame-wise + kept-pair cal. (-20%)",
           "ACED robust dev.-aware, frame-wise + kept-pair cal.", "ACED dev.-aware + kept-pair cal.",
           "ACED + certification 5%", "ACED dev.-aware + certification 5%", "ACED robust dev.-aware + certification 5%"]


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "rev2":
        main(perts=["device_x1.25", "device_x1.5", "device_x2", "device_x0.5"], pols=REV2_DEVICE, merge=True)
        main(perts=["hardware_like"], pols=REV2_HW, merge=True)
        main(perts=["hardware_frames"], pols=["Oracle (true model)", "Oracle", "ACED", "ACED (device-aware)",
                                              "ACED robust, device-aware"] + REV2_HW, merge=True)
    elif len(sys.argv) > 1 and sys.argv[1] == "rev3":
        # rerun every controller that abstains or certifies (fixed certification; violation among
        # delivering epochs and per pair recorded), in every perturbation where it was run before
        rows = json.loads((ROOT / "results" / "robustness.json").read_text())
        pairs = sorted({(r["perturbation"], r["policy"]) for r in rows
                        if "robust" in r["policy"] or "certification" in r["policy"]})
        for pert in sorted({p for p, _ in pairs}):
            main(perts=[pert], pols=[q for p, q in pairs if p == pert], merge=True)
    elif len(sys.argv) > 1 and sys.argv[1] == "fill":
        main(perts=["device_x0.5", "device_x1.25", "device_x1.5", "hardware_frames", "pair_corr_0.02"],
             pols=["ACED robust (abstention + LCB z=1)", "Tomography 10% + heralds", "DEJMPS R=3"], merge=True)
    elif len(sys.argv) > 1 and sys.argv[1] == "keptcal":
        main(perts=["hardware_like"], pols=[p for p in REV2_HW if "kept-pair cal." in p], merge=True)
        main(perts=["hardware_like", "hardware_frames"], pols=["ACED, calibrated device", "ACED, calibrated device (-20%)"],
             merge=True)
    elif len(sys.argv) > 1 and sys.argv[1] == "cert":
        cert = ["ACED + certification 5%", "ACED dev.-aware + certification 5%", "ACED robust dev.-aware + certification 5%"]
        main(perts=["device_x0.5", "device_x1.25", "device_x1.5", "device_x2", "hardware_like", "hardware_frames"],
             pols=cert, merge=True)
    elif len(sys.argv) > 1 and sys.argv[1] == "extra":
        base = ["Oracle (true model)", "Oracle", "ACED", "ACED (device-aware)", "ACED robust, device-aware"]
        main(perts=["device_x1.25", "device_x1.5", "device_x0.5", "pair_corr_0.02"], pols=base, merge=True)
        main(perts=["hardware_like"], pols=["ACED + margin 0.015", "ACED robust, device-aware + margin 0.015"],
             merge=True)
    else:
        main()
