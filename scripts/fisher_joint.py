"""Joint identifiability of link state and device from heralds (expected Fisher information).

Parameters phi = (y_X, y_Z, y_Y, t_2, t_m): additive log-ratio coordinates of the Bell-diagonal link
state and the log calibration factors of the two-qubit gate error p2 and of the readout error p_m
(the parameters marginalized by the device-aware filter). For an epoch of N raw pairs running the
frame sequence a, round r yields n_r ~ N/2 * prod_{s<r} P_s / 2 heralds with success probability P_r,
so the expected Fisher information is sum_r E[n_r] grad P_r grad P_r^T / (P_r (1 - P_r)).
Optionally a fraction of the pairs is measured in ZZ, XX, YY (tomography).

We report, per data design, the Cramer-Rao bound on the device factors (with the link state unknown)
per epoch, the number of epochs of a *static* link needed to know each factor to +-10%, and the
smallest eigenvalue of the Fisher matrix (0 = not identifiable). Drift makes these numbers optimistic.
Results -> results/fisher_joint.json
"""
from __future__ import annotations

import json
import sys
from dataclasses import replace
from itertools import product
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).parent))

from aced.bell import LocalNoise, distill_round, qber, undetected_error  # noqa: E402
from run_paper_benchmark import NISQ  # noqa: E402

N = 256
H = 1e-5


def unpack(phi):
    y = phi[:3]
    z = np.concatenate([[0.0], y])
    q = np.exp(z - z.max())
    q /= q.sum()
    dev = replace(NISQ, p2=NISQ.p2 * np.exp(phi[3]), pm=NISQ.pm * np.exp(phi[4]))
    return q, dev


def stats(phi, frames, tomo_frac):
    """Vector of (expected count, probability) per Bernoulli stream."""
    q, dev = unpack(phi)
    out = []
    n = (1 - tomo_frac) * N / 2
    qq = q
    for f in frames:
        qq, p = distill_round(qq, f, dev)
        out.append((n, float(p)))
        n = n * p / 2
    if tomo_frac:
        m = 2 * dev.pm * (1 - dev.pm)
        for e in qber(q):
            out.append((tomo_frac * N / 3, float(e * (1 - m) + (1 - e) * m)))
    return out


def fisher(phi, designs):
    """designs: list of (frames, tomo_frac) run in successive epochs on the same static link."""
    J = np.zeros((5, 5))
    for frames, tf in designs:
        base = stats(phi, frames, tf)
        grads = []
        for k in range(5):
            d = np.zeros(5)
            d[k] = H
            up = stats(phi + d, frames, tf)
            dn = stats(phi - d, frames, tf)
            grads.append([(u[1] - v[1]) / (2 * H) for u, v in zip(up, dn)])
        G = np.array(grads)                              # (5, streams)
        for j, (n, p) in enumerate(base):
            J += n * np.outer(G[:, j], G[:, j]) / (p * (1 - p))
    return J


def summarize(J, n_designs):
    ev = np.linalg.eigvalsh(J)
    if ev[0] <= 1e-9 * ev[-1]:                           # rank deficient: not identifiable
        return {"identifiable": False, "rank": int(np.sum(ev > 1e-9 * ev[-1])),
                "min_eig_per_epoch": 0.0, "sd_logfactor_p2_per_epoch": None, "sd_logfactor_pm_per_epoch": None,
                "epochs_10pct_p2": None, "epochs_10pct_pm": None}
    try:
        C = np.linalg.inv(J) * n_designs                 # CRB per epoch of this design
        sd = np.sqrt(np.clip(np.diag(C), 0, None))
        epochs = (sd[3:] / 0.1) ** 2                     # epochs to reach +-10% on each factor
    except np.linalg.LinAlgError:
        sd, epochs = np.full(5, np.inf), np.full(2, np.inf)
    return {"identifiable": True, "rank": 5, "min_eig_per_epoch": float(ev[0] / n_designs), "cond": float(ev[-1] / max(ev[0], 1e-300)),
            "sd_logfactor_p2_per_epoch": float(sd[3]), "sd_logfactor_pm_per_epoch": float(sd[4]),
            "epochs_10pct_p2": float(epochs[0]), "epochs_10pct_pm": float(epochs[1])}


def frame_for(u):
    return next(f for f in range(6) if undetected_error(f) == u)


def main():
    states = {"Z-dominated": np.array([0.87, 0.02, 0.09, 0.02]),
              "isotropic": np.array([0.88, 0.04, 0.04, 0.04]),
              "XY-mixed": np.array([0.87, 0.05, 0.02, 0.06])}
    fZ, fX, fY = frame_for(2), frame_for(1), frame_for(3)
    designs = {
        "one frame, R=1": [((fX,), 0.0)],
        "three frames cycled, R=1": [((fX,), 0.0), ((fZ,), 0.0), ((fY,), 0.0)],
        "one sequence, R=2": [((fX, fZ), 0.0)],
        "one sequence, R=3": [((fX, fZ, fY), 0.0)],
        "three sequences cycled, R=3": [((fX, fZ, fY), 0.0), ((fZ, fY, fX), 0.0), ((fY, fX, fZ), 0.0)],
        "tomography 10% + one sequence, R=3": [((fX, fZ, fY), 0.10)],
    }
    out = {}
    for sname, q in states.items():
        phi = np.concatenate([np.log(q[1:] / q[0]), [0.0, 0.0]])
        out[sname] = {}
        for dname, des in designs.items():
            out[sname][dname] = summarize(fisher(phi, des), len(des))
    (ROOT / "results" / "fisher_joint.json").write_text(json.dumps(out, indent=1))
    for s, v in out.items():
        print(s)
        for d, r in v.items():
            if not r["identifiable"]:
                print(f"  {d:38s} not identifiable (rank {r['rank']} of 5)")
                continue
            print(f"  {d:38s} sd(p2)={r['sd_logfactor_p2_per_epoch']:.3g} "
                  f"sd(pm)={r['sd_logfactor_pm_per_epoch']:.3g} epochs10%: {r['epochs_10pct_p2']:.3g}/{r['epochs_10pct_pm']:.3g}")


if __name__ == "__main__":
    main()
