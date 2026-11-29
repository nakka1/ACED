"""Standalone validation of ACED inside SeQUeNCe (>= 1.2, Python >= 3.12).

Part A  open loop : fixed protocols, compare SeQUeNCe's measured herald rates
                    and delivered fidelity with ACED's model (with and without
                    the storage-time term).
Part B  closed loop: ACED and baselines controlling a drifting link inside
                    SeQUeNCe, two memory regimes, three drift scenarios.

Usage: python scripts/run_sequence_validation.py [open|closed|all] [--seeds S] [--epochs T] [--procs P]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from collections import defaultdict
from dataclasses import replace
from multiprocessing import Pool
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from aced.bell import DEJMPS_FRAME, LocalNoise, distill_round, frame_name, memory_idle_channel, pauli_idle  # noqa: E402
from aced.link import SCENARIOS  # noqa: E402
from aced.planner import Action  # noqa: E402
from aced.policies import Policy, PolicyConfig  # noqa: E402
from aced_seq.harness import SeqConfig, SeqHarness  # noqa: E402

REGIMES = {
    "benign": dict(coherence_time=1.0, decoherence_errors=(1 / 3, 1 / 3, 1 / 3)),
    "ageing": dict(coherence_time=0.1, decoherence_errors=(0.05, 0.05, 0.9)),
}


def device_model(cfg: SeqConfig) -> LocalNoise:
    return LocalNoise(pglob=1 - cfg.gate_fid ** 2, pm=1 - cfg.meas_fid)


# ---------------------------------------------------------------------------
# Part A
# ---------------------------------------------------------------------------
def open_loop_one(task):
    regime, T2, frames, epochs = task
    cfg = SeqConfig(seed=0, coherence_time=T2, decoherence_errors=(0.05, 0.05, 0.9))
    base = device_model(cfg)
    sc = replace(SCENARIOS["static"], T=epochs)
    q = sc.generate(2)
    pol = Policy(PolicyConfig("fixed", "fixed", fixed_action=Action(tuple(frames))), base,
                 cfg.F_target, np.random.default_rng(1))
    rec = SeqHarness(cfg, q, pol).run()[3:]
    her = defaultdict(lambda: [0, 0])
    st = defaultdict(list)
    F = []
    for r in rec:
        for k, v in r["herald_groups"].items():
            her[k][0] += v[0]
            her[k][1] += v[1]
        for k, v in r["storage"].items():
            st[k].append(v)
        F += r["deliv_F"]
    st = {k: float(np.mean(v)) for k, v in st.items()}

    def predict(age: bool):
        qq, ps = q[0], []
        for r, f in enumerate(frames):
            idle = memory_idle_channel(st.get(str(r), 0.0), T2, cfg.decoherence_errors) if age else (0, 0, 0)
            qq, p = distill_round(qq, f, replace(base, idle_x=idle[0], idle_y=idle[1], idle_z=idle[2]))
            ps.append(float(p))
        fin = memory_idle_channel(st.get("final", 0.0), T2, cfg.decoherence_errors) if age else (0, 0, 0)
        return float(pauli_idle(qq, *fin)[0]), ps

    F0, p0 = predict(False)
    F1, p1 = predict(True)
    meas = [her[",".join(map(str, frames[:r + 1]))] for r in range(len(frames))]
    return {"regime": regime, "T2": T2, "frames": list(frames),
            "frame_names": [frame_name(f).split(",")[0] for f in frames],
            "storage_us": {k: v * 1e6 for k, v in st.items()},
            "herald_n": [n for n, s in meas], "herald_meas": [s / n if n else None for n, s in meas],
            "herald_model_noage": p0, "herald_model_storage": p1,
            "F_meas": float(np.mean(F)), "F_meas_se": float(np.std(F) / np.sqrt(len(F))), "n_deliv": len(F),
            "F_model_noage": F0, "F_model_storage": F1}


def run_open(epochs, procs):
    frames_list = [(DEJMPS_FRAME, 0), (2, 0), (0, 2), (DEJMPS_FRAME, 0, DEJMPS_FRAME)]
    tasks = [(reg, T2, fr, epochs) for reg, T2 in (("sem envelhecimento", 1000.0), ("envelhecimento forte", 0.02))
             for fr in frames_list]
    with Pool(procs) as p:
        res = p.map(open_loop_one, tasks)
    (ROOT / "results" / "seq_openloop.json").write_text(json.dumps(res, indent=1))
    for r in res:
        print(r["regime"], r["frame_names"], "F meas %.4f model %.4f / %.4f" %
              (r["F_meas"], r["F_model_noage"], r["F_model_storage"]))


# ---------------------------------------------------------------------------
# Part B
# ---------------------------------------------------------------------------
def policies(cfg: SeqConfig):
    mm = {"memory_model": (cfg.coherence_time, cfg.decoherence_errors)}
    D = DEJMPS_FRAME
    return {
        "Omniscient until-target (DEJMPS)": (None, "target_oracle", None),
        "Oracle (raw state known)": (PolicyConfig("o", "oracle", extra=mm), "policy", None),
        "ACED": (PolicyConfig("a", "adaptive", use_heralds=True, planner="chance", extra=mm), "policy", None),
        "ACED self-calibrating": (PolicyConfig("a", "adaptive", use_heralds=True, planner="chance",
                                               device_range=2.5, extra=mm), "policy", None),
        "ACED without storage model": (PolicyConfig("a", "adaptive", use_heralds=True, planner="chance"),
                                       "policy", None),
        "ACED wrong gate-noise structure": (PolicyConfig("a", "adaptive", use_heralds=True, planner="chance",
                                                         extra=mm), "policy",
                                            LocalNoise(p2=1 - cfg.gate_fid, pm=1 - cfg.meas_fid)),
        "Tomography 10%": (PolicyConfig("t", "adaptive", tomo_frac=0.1, planner="chance", extra=mm),
                           "policy", None),
        "Tomography 10% + heralds": (PolicyConfig("th", "adaptive", tomo_frac=0.1, use_heralds=True, planner="chance",
                                                  extra=mm), "policy", None),
        "ACED robust, device-aware": (PolicyConfig("ar", "adaptive", use_heralds=True, planner="chance", device_range=2.5,
                                                   extra={**mm, "abstain": True, "lcb_z": 1.0}), "policy", None),
        # revision 2: one-sided device prior (device never better than its calibration), control latency
        "ACED self-calibrating, floor": (PolicyConfig("af", "adaptive", use_heralds=True, planner="chance",
                                                      device_range=2.5, extra={**mm, "device_floor": True}),
                                         "policy", None),
        "ACED robust, device-aware, floor": (PolicyConfig("arf", "adaptive", use_heralds=True, planner="chance",
                                                          device_range=2.5,
                                                          extra={**mm, "abstain": True, "lcb_z": 1.0,
                                                                 "device_floor": True}), "policy", None),
        "ACED self-calibrating, one-epoch delay": (PolicyConfig("ad", "adaptive", use_heralds=True, planner="chance",
                                                                device_range=2.5, extra={**mm, "plan_delay": 1}),
                                                   "policy", None),
        "ACED self-calibrating, coverage 1/5": (PolicyConfig("acv", "adaptive", use_heralds=True, planner="chance",
                                                             device_range=2.5, extra={**mm, "coverage_every": 5}),
                                                "policy", None),
        "DEJMPS R=2": (PolicyConfig("d", "fixed", fixed_action=Action((D, 0))), "policy", None),
        "DEJMPS R=3": (PolicyConfig("d", "fixed", fixed_action=Action((D, 0, D))), "policy", None),
    }


def closed_one(task):
    regime, scen, seed, pname, epochs = task
    cfg = SeqConfig(seed=seed, **REGIMES[regime])
    q = replace(SCENARIOS[scen], T=epochs).generate(seed)
    pc, mode, override = policies(cfg)[pname]
    noise = override if override is not None else device_model(cfg)
    pol = Policy(pc, noise, cfg.F_target, np.random.default_rng(1000 * seed + 3)) if pc else None
    t0 = time.time()
    rec = SeqHarness(cfg, q, pol, mode).run()
    s = SeqHarness.summarize(rec)
    s.update({"regime": regime, "scenario": scen, "seed": seed, "policy": pname, "wall_s": time.time() - t0,
              "series": {"good": [r["good"] for r in rec], "raw": [r["raw"] for r in rec],
                         "delivered": [r["delivered"] for r in rec], "depth": [r["depth"] for r in rec]}})
    return s


def run_closed(seeds, epochs, procs):
    tasks = [(reg, sc, seed, p, epochs) for reg in REGIMES for sc in ("fast_drift", "jumps", "diurnal")
             for seed in range(seeds) for p in policies(SeqConfig())]
    out, t0 = [], time.time()
    with Pool(procs) as pool:
        for i, r in enumerate(pool.imap_unordered(closed_one, tasks, chunksize=1)):
            out.append(r)
            if (i + 1) % 9 == 0 or i + 1 == len(tasks):
                print(f"[closed] {i + 1}/{len(tasks)} {time.time() - t0:.0f}s", flush=True)
                (ROOT / "results" / "seq_closedloop.json").write_text(json.dumps(out))
    (ROOT / "results" / "seq_closedloop.json").write_text(json.dumps(out))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("which", nargs="?", default="all")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--procs", type=int, default=1)
    a = ap.parse_args()
    if a.which in ("open", "all"):
        run_open(40, a.procs)
    if a.which in ("closed", "all"):
        run_closed(a.seeds, a.epochs, a.procs)


if __name__ == "__main__":
    main()
