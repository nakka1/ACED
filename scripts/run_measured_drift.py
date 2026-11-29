"""Narrowband memory platform with the MEASURED polarization drift of a deployed 14.4-km urban fibre
(Kucera et al., npj Quantum Inf. 10, 88 (2024); data: Zenodo 13369496, CC-BY 4.0; seven days, Feb 2023).

Everything except the coherent rotation is as in run_narrowband.py (source depolarization lam = 0.04, memory
dephasing about a fixed axis with an Ornstein-Uhlenbeck waiting time, NISQ device with p_mem = 0.005, N = 64 pairs
per epoch, targets 0.95 and 0.97). The rotation of the fibre is taken from the data:
  * an epoch lasts EPOCH_S = 60 s (64 pairs per minute); its pairs are spread uniformly over the epoch, so the
    epoch channel is the average of the measured channels R(t) over the epoch (drift inside an epoch acts as
    extra dephasing);
  * "reference K": the compensating rotation is set from the reference light at the start of every K-th epoch
    (K = 1: every minute; K = 10: every ten minutes), i.e. the residual is R(t_ref)^T R(t);
  * "tomo": nine-setting tomography on 9 stored pairs per epoch (forgetting 0.95), as in run_narrowband.py;
  * "none": compensated once at the start of the run; "ideal": Kabsch optimum of each epoch channel.
The data are cleaned of reference-switch failures (real_kucera_load.clean) and cut into epochs; runs are
consecutive blocks of T = 400 valid epochs (6.7 h), which may span gaps in the record (the reference is then
refreshed at the first epoch after the gap). Windows do not overlap; seeds 500+ index the windows (fresh seeds).
Stokes axes (S1, S2, S3) are mapped to the Pauli axes (z, x, y); the memory dephasing acts about z.
Memory dephasing: with the carbon-memory robustness of Bradley et al., npj QI 8, 122 (2022) (coherence 1/e after
N_1/e = 1.33e5 entangling attempts), the mean p_z = 0.029 corresponds to ~8e3 attempts of waiting.
Results -> results/measured_drift.json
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

from aced.compensation import M_dephasing_z, M_depolarizing, TomoCompensator, best_rotation, populations  # noqa
from aced.policies import Policy  # noqa: E402
from aced.sim import simulate, violation_stats  # noqa: E402
from run_narrowband import COMP_PAIRS, DEVICE, FORGET, N, TARGETS, configs, wait_process  # noqa: E402

EPOCH_S = 60.0
T = 400
LAM = 0.04
MIN_SAMPLES = 10
PI = np.array([[0, 1, 0], [0, 0, 1], [1, 0, 0]], float)     # Stokes (S1,S2,S3) -> Pauli (x,y,z) = (S2,S3,S1)
CLEAN = ROOT / "data" / "real" / "kucera_clean.npz"
EPOCHS = ROOT / "data" / "real" / "kucera_epochs.npz"
DST = ROOT / "results" / "measured_drift.json"
COMPS = ("reference1", "reference10", "tomo")


def build_epochs():
    """Per valid 60-s epoch: first-sample rotation R_ref and the epoch-mean rotation Rbar (both in Pauli axes)."""
    if EPOCHS.exists():
        z = np.load(EPOCHS)
        return z["t0"], z["Rref"], z["Rbar"], z["seg"]
    if not CLEAN.exists():
        from real_kucera_load import clean, load, rotations
        a = load("drift")
        R = rotations(a)
        g = ~clean(a, R)
        np.savez_compressed(CLEAN, t=a[g, 0], R=R[g], P1=a[g, 8], P2=a[g, 9])
    z = np.load(CLEAN)
    t, R = z["t"], z["R"]
    R = np.einsum("ij,njk,lk->nil", PI, R, PI)
    from real_kucera_load import segments
    sg = segments(t)
    k = np.floor((t - t[0]) / EPOCH_S).astype(int)
    t0, Rref, Rbar, seg = [], [], [], []
    for e in np.unique(k):
        idx = np.where(k == e)[0]
        if len(idx) < MIN_SAMPLES or len(np.unique(sg[idx])) > 1:
            continue
        t0.append(t[idx[0]])
        Rref.append(R[idx[0]])
        Rbar.append(R[idx].mean(axis=0))
        seg.append(sg[idx[0]])
    t0, Rref, Rbar, seg = map(np.array, (t0, Rref, Rbar, seg))
    # a new segment also starts where consecutive valid epochs are not adjacent in time
    newseg = np.r_[True, np.diff(t0) > 1.5 * EPOCH_S]
    seg = np.cumsum(newseg)
    np.savez_compressed(EPOCHS, t0=t0, Rref=Rref, Rbar=Rbar, seg=seg)
    return t0, Rref, Rbar, seg


def n_windows():
    return len(build_epochs()[0]) // T


def window(seed):
    t0, Rref, Rbar, seg = build_epochs()
    w = seed - 500
    s = slice(w * T, (w + 1) * T)
    return t0[s], Rref[s], Rbar[s], seg[s]


def link_states(seed, comp):
    t0, Rref, Rbar, seg = window(seed)
    w = wait_process(seed, T)
    rng = np.random.default_rng(30_000 + seed)
    tc = TomoCompensator(forget=FORGET, m_ro=2 * DEVICE.pm * (1 - DEVICE.pm), rng=rng)
    Rcal = Rref[0].T                           # calibrated once at the start of the run
    q = np.empty((T, 4))
    Rc = Rcal
    K = int(comp[9:]) if comp.startswith("reference") else None
    resid = np.empty(T)
    for i in range(T):
        pz = 0.5 * (1 - np.exp(-2 * w[i]))
        store = M_dephasing_z(pz) @ M_depolarizing(LAM)
        ch = Rbar[i]                            # channel of this epoch in the lab frame
        if K is not None:
            if i % K == 0 or (i > 0 and seg[i] != seg[i - 1]):
                Rc = Rref[i].T
            C = Rc @ ch
        elif comp == "none":
            C = Rcal @ ch
        elif comp == "ideal":
            C = best_rotation(ch) @ ch
        else:
            C = tc.R @ (Rcal @ ch)
            tc.measure(store @ Rcal @ ch, COMP_PAIRS)
        resid[i] = 1 - (1 + np.trace(C)) / 4
        q[i] = populations(store @ C)
    overhead = COMP_PAIRS if comp == "tomo" else 0.0
    return q, overhead, resid, t0


def one(task):
    seed, Ft, comp, pname = task
    q, over, resid, t0 = link_states(seed, comp)
    n_prod = int(round(N - over))
    rng = np.random.default_rng(1000 * seed + 17)
    pol = Policy(configs()[pname], DEVICE, Ft, rng)
    r = simulate(pol, q, DEVICE, Ft, n_prod, rng)
    scale = n_prod / N
    return {"seed": seed, "F_target": Ft, "comp": comp, "policy": pname,
            "goodput": float(r["goodput"].mean() * scale), "violation": float(r["violation"].mean()),
            "abstain": float(r["abstain"].mean()), "depth": float(r["depth"].mean()),
            "F_raw": float(q[:, 0].mean()), "resid": float(resid.mean()),
            "overhead": float(r["overhead"].mean() * scale + over / N),
            "goodput_t": [float(x) for x in r["goodput"] * scale],
            "viol_t": [int(x) for x in r["violation"]], "depth_t": [float(x) for x in r["depth"]],
            **violation_stats(r)}


if __name__ == "__main__":
    nw = n_windows()
    seeds = range(500, 500 + nw)
    print(f"[measured] {nw} windows of {T} epochs", flush=True)
    tasks = [(k, Ft, c, p) for Ft in TARGETS for k in seeds for c in COMPS for p in configs()]
    tasks += [(k, Ft, c, p) for Ft in TARGETS for k in seeds for c in ("none", "ideal") for p in ("Oracle", "ACED")]
    done = json.loads(DST.read_text()) if DST.exists() else []
    seen = {(r["seed"], r["F_target"], r["comp"], r["policy"]) for r in done}
    tasks = [t for t in tasks if t not in seen]
    tasks.sort(key=lambda t: t[3] in ("Oracle", "DEJMPS R=1", "DEJMPS R=2", "DEJMPS R=3"))
    print(f"[measured] {len(tasks)} runs to do", flush=True)
    t_0 = time.time()
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 2) as pool:
        for i, r in enumerate(pool.imap_unordered(one, tasks, chunksize=2)):
            done.append(r)
            if (i + 1) % 50 == 0 or i + 1 == len(tasks):
                print(f"[measured] {i + 1}/{len(tasks)} {time.time() - t_0:.0f}s", flush=True)
                DST.write_text(json.dumps(done))
