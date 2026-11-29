"""Load the polarization-drift data of Kucera et al., npj Quantum Inf. 10 (2024) (Zenodo 13369496, CC-BY 4.0).

Each line: time, one diagnostic column, Stokes vectors (3+3) of two reference polarizations after the 14.4-km fibre,
two detector powers. Old files store seconds since the start of the measurement; later files store time stamps.
Returns absolute times (s since 2023-02-09 00:00, local time) and the SO(3) rotation of the fibre relative to the
first sample, M(t) = P(t) P(0)^-1 with P = [s1, s2, s1 x s2] (as in the authors' PlotFid_2.m), projected on SO(3).
"""
from __future__ import annotations

import datetime as dt
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "real"
T0 = dt.datetime(2023, 2, 9)
STARTS = {"Drift_09022023": dt.datetime(2023, 2, 9, 12, 55), "Drift_10022023": dt.datetime(2023, 2, 10, 18, 11)}


def _files(folder):
    fs = list(folder.glob("*.txt"))
    return sorted(fs, key=lambda f: int(re.findall(r"_(\d+)_", f.name)[0] if "Drift_" in f.name and
                                        f.name.count("_") >= 2 else re.findall(r"(\d+)", f.name)[-1]))


def _parse(f, start):
    rows = []
    for line in f.read_text().split("\n"):
        tok = line.split()
        if not tok:
            continue
        if "-" in tok[0] and ":" in tok[1]:
            t = dt.datetime.strptime(tok[0] + " " + tok[1][:15], "%m-%d-%Y %H:%M:%S:%f")
            vals = [float(x) for x in tok[2:]]
        else:
            t = start + dt.timedelta(seconds=float(tok[0]))
            vals = [float(x) for x in tok[1:]]
        rows.append([(t - T0).total_seconds()] + vals)
    return rows


def load(which="drift"):
    base = DATA / ("PolarizationDrift/PolarizationDrift" if which == "drift" else
                   "PolarizationDriftAfterStab/PolarizationDriftAfterStab/Data")
    rows = []
    if which == "drift":
        for sub, start in STARTS.items():
            for f in _files(base / sub):
                rows += _parse(f, start)
    else:
        for f in _files(base):
            rows += _parse(f, None)
    a = np.array(rows)
    a = a[np.argsort(a[:, 0])]
    return a


def frames(a):
    s1, s2 = a[:, 2:5], a[:, 5:8]
    s1 = s1 / np.linalg.norm(s1, axis=1, keepdims=True)
    s2 = s2 / np.linalg.norm(s2, axis=1, keepdims=True)
    s3 = np.cross(s1, s2)
    s3 /= np.linalg.norm(s3, axis=1, keepdims=True)
    return np.stack([s1, s2, s3], axis=2)          # columns


def so3(M):
    U, _, Vt = np.linalg.svd(M)
    d = np.sign(np.linalg.det(U @ Vt))
    return U @ np.diag([1, 1, d]) @ Vt


def rotations(a):
    P = frames(a)
    P0inv = np.linalg.inv(P[0])
    return np.array([so3(p @ P0inv) for p in P])


def angle(R):
    return np.arccos(np.clip((np.trace(R, axis1=-2, axis2=-1) - 1) / 2, -1, 1))


def clean(a, R, spike=0.1, agree=0.05, dot_tol=0.1):
    """Flag switch failures: reference Stokes vectors far from their usual overlap, and isolated spikes (a sample
    that differs from both neighbours by more than `spike` rad while the neighbours agree within `agree`)."""
    d = np.sum(a[:, 2:5] * a[:, 5:8], 1)
    bad = np.abs(d - np.median(d)) > dot_tol
    for _ in range(3):
        idx = np.where(~bad)[0]
        Rg = R[idx]
        a_prev = angle(np.einsum("nij,nkj->nik", Rg[1:-1], Rg[:-2]))
        a_next = angle(np.einsum("nij,nkj->nik", Rg[1:-1], Rg[2:]))
        a_nb = angle(np.einsum("nij,nkj->nik", Rg[2:], Rg[:-2]))
        sp = (a_prev > spike) & (a_next > spike) & (a_nb < agree)
        if not sp.any():
            break
        bad[idx[1:-1][sp]] = True
    return bad


def segments(t, gap=60.0):
    return np.cumsum(np.r_[0, np.diff(t) > gap])
