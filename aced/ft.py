"""Fault-tolerant regime analysis.

Setting: each node stores *logical* qubits (surface code, distance d).  Raw
physical Bell pairs from the channel are teleported into logical pairs, so the
link noise (anisotropic, drifting) is inherited, while local operations are
logical Clifford gates with error p_L(d).  ACED's round is Clifford-only
(bilateral CNOT, single-qubit Cliffords, Z measurement): transversal /
lattice-surgery friendly, no magic states.

We ask: how many raw pairs are consumed per output pair to reach a logical
infidelity epsilon, for DEJMPS (fixed schedule), BBPSSW and a frame-adaptive
schedule (what ACED converges to when its estimate is accurate)?
"""
from __future__ import annotations

import numpy as np

from .bell import DEJMPS_FRAME, N_FRAMES, LocalNoise, distill_round


def surface_code_pL(d: int, p_phys: float = 1e-3, p_th: float = 1e-2, A: float = 0.1) -> float:
    return A * (p_phys / p_th) ** ((d + 1) / 2)


def logical_noise(d: int | None, idle_steps: float = 10.0, **kw) -> LocalNoise:
    """Local noise with logical ops.  d=None -> perfect local operations."""
    if d is None:
        return LocalNoise()
    pL = surface_code_pL(d, **kw)
    return LocalNoise(p1=pL, p2=2 * pL, pm=pL, pmem=idle_steps * pL)


def trajectory(q0, schedule: str, noise: LocalNoise, rmax: int, beam: int = 48):
    """Best (infidelity, raw pairs per output) reachable at each depth.

    schedule: 'dejmps' | 'bbpssw' | 'adaptive' (beam search over the 6 frames,
    keeping the Pareto front of (fidelity, yield) at every depth).
    Returns arrays eps[r], cost[r] for r = 0..rmax.
    """
    q0 = np.asarray(q0, float)
    eps, cost = [q0[1:].sum()], [1.0]   # sum of error weights (no 1-F cancellation)
    if schedule in ("dejmps", "bbpssw"):
        q, y = q0, 1.0
        for r in range(rmax):
            if schedule == "dejmps":
                q, p = distill_round(q, DEJMPS_FRAME if r % 2 == 0 else 0, noise)
            else:
                q, p = distill_round(q, 0, noise, twirl=True)
            y *= p / 2
            eps.append(q[1:].sum())
            cost.append(1 / y)
        return np.array(eps), np.array(cost)
    # adaptive beam search
    front = [(q0, 1.0)]
    for r in range(rmax):
        cand = []
        for q, y in front:
            for f in range(N_FRAMES):
                qo, p = distill_round(q, f, noise)
                cand.append((qo, y * p / 2))
        # Pareto filter on (fidelity, yield), then keep the `beam` best by fidelity
        cand.sort(key=lambda c: c[0][1:].sum())      # by infidelity (precise near F=1)
        pareto, best_y = [], -1.0
        for c in cand:
            if c[1] > best_y + 1e-15:
                pareto.append(c)
                best_y = c[1]
        front = pareto[:beam]
        bq, by = front[0]
        eps.append(bq[1:].sum())
        cost.append(1 / by)
    return np.array(eps), np.array(cost)


def cost_to_reach(eps_arr, cost_arr, target):
    ok = np.where(eps_arr <= target)[0]
    return (float(cost_arr[ok[0]]), int(ok[0])) if len(ok) else (np.inf, -1)


def fit_cost_exponent(eps_arr, cost_arr, eps_max=1e-6, eps_min=1e-250):
    """Fit cost ~ log(1/eps)^kappa on the asymptotic tail eps_min < eps < eps_max.

    Cost doubles per round (2->1), so kappa = log 2 / log g where g is the
    per-round growth factor of log(1/eps).  Numerically g ~ 1.5 for both the
    DEJMPS alternation and the adaptive schedule (kappa ~ 1.7); BBPSSW only
    converges geometrically, so its cost is not polylogarithmic at all.
    """
    eps_arr, cost_arr = np.asarray(eps_arr), np.asarray(cost_arr)
    m = (eps_arr < eps_max) & (eps_arr > eps_min) & np.isfinite(cost_arr)
    if m.sum() < 3:
        return np.nan
    x = np.log(np.log(1 / eps_arr[m]))
    y = np.log(cost_arr[m])
    return float(np.polyfit(x, y, 1)[0])



def log_growth_factor(eps_arr, eps_max=1e-6, eps_min=1e-250):
    """Mean per-round ratio log(1/eps_{r+1}) / log(1/eps_r) on the tail."""
    e = np.asarray(eps_arr)
    m = (e < eps_max) & (e > eps_min)
    L = np.log(1 / e[m])
    return float(np.exp(np.mean(np.log(L[1:] / L[:-1])))) if len(L) > 2 else np.nan
