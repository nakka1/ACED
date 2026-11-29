"""Compare several hardware runs (days, twirling on/off) and summarize the no-round controls.

For each run: per-frame parity bias beta_f (pattern pooling, Proposition 2), the pattern test,
and, if the run has control circuits, the herald flip rate and the kept-pair Bell-label error
caused by preparation and read-out alone. Across runs: z-scores and a chi-square test that each
frame's beta is the same in all runs.
Usage: python hardware/compare_runs.py results/ibm_hw_A.json results/ibm_hw_B.json [...]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import chi2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).parent))

from analyze_ibm_hardware import HardwareData, _bits  # noqa: E402

from aced.bell import LABELS  # noqa: E402


def controls(raw):
    if not raw.get("control"):
        return None
    flips = n = 0
    bell_err = []
    for r in raw["control"]:
        even_ideal = r["e2"] in ("I", "Z")
        wrong_label = tot = 0
        for b, c in r["counts"].items():
            c0, c1, zb, xb = _bits(b)
            n += c
            tot += c
            flips += c * ((c0 == c1) != even_ideal)
            wrong_label += c * (LABELS[xb | (zb << 1)] != r["e1"])
        bell_err.append(wrong_label / tot)
    return {"herald_flip": flips / n, "herald_flip_se": float(np.sqrt(flips / n * (1 - flips / n) / n)),
            "kept_bell_error": float(np.mean(bell_err))}


def summarize(path):
    hw = HardwareData(path)
    pats = [hw.pattern_test(f) for f in range(6)]
    return {"file": Path(path).name, "backend": hw.raw["backend"], "job": hw.raw["job_id"],
            "time": hw.raw["timestamp_utc"], "twirling": hw.raw.get("twirling"), "layout": hw.raw["layout"],
            "beta": [p["beta"] for p in pats], "beta_se": [p["beta_se"] for p in pats],
            "pattern_min_p": min(min(p["even"]["p_value"], p["odd"]["p_value"]) for p in pats),
            "controls": controls(hw.raw)}


def main(paths):
    runs = [summarize(p) for p in paths]
    B = np.array([r["beta"] for r in runs])
    S = np.array([r["beta_se"] for r in runs])
    w = 1 / S ** 2
    bbar = (w * B).sum(0) / w.sum(0)
    chi = ((B - bbar) ** 2 * w).sum(0)
    dof = len(runs) - 1
    out = {"runs": runs, "beta_mean": bbar.tolist(),
           "beta_equal_across_runs": [{"frame": f, "chi2": float(chi[f]), "dof": dof,
                                       "p": float(chi2.sf(chi[f], dof)) if dof else None} for f in range(6)],
           "beta_equal_all_frames_p": float(chi2.sf(chi.sum(), 6 * dof)) if dof else None}
    dst = ROOT / "results" / "ibm_hw_comparison.json"
    dst.write_text(json.dumps(out, indent=1))
    for r in runs:
        print(r["file"], r["time"], "twirl" if r["twirling"] else "no-twirl",
              np.round(r["beta"], 3), "controls:", r["controls"])
    print("beta equal across runs, per frame p:", [round(x["p"], 3) if x["p"] is not None else None
                                                   for x in out["beta_equal_across_runs"]])


if __name__ == "__main__":
    main(sys.argv[1:])
