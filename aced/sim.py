"""Epoch-level Monte-Carlo simulator of a link running a distillation policy."""
from __future__ import annotations

import numpy as np

from .bell import LocalNoise, distill_round, qber, undetected_error
from .policies import PROBE_FRAMES, Policy


def simulate(policy: Policy, q_true: np.ndarray, noise_true: LocalNoise, F_target: float,
             N: int, rng) -> dict:
    T = q_true.shape[0]
    rec = {k: np.zeros(T) for k in
           ("goodput", "F_out", "depth", "violation", "n_out", "est_err", "overhead", "yield",
            "p_ok", "F_pred", "abstain", "u1", "xerr_X", "xerr_Z", "xerr_Y")}
    m_ro = 2 * noise_true.pm * (1 - noise_true.pm)
    for t in range(T):
        q = q_true[t]
        policy.q_true_now = q
        plan = policy.plan(t)
        a = plan.action
        rec["p_ok"][t] = getattr(policy, "last_pok", np.nan)
        rec["F_pred"][t] = getattr(policy, "last_Fpred", np.nan)
        obs = {"action": a, "heralds": [], "probes": [], "tomo": {}}

        n_tomo = int(round(plan.tomo_frac * N / 3)) * 3
        n_probe = int(round(plan.probe_frac * N / 6)) * 6
        n_prod = N - n_tomo - n_probe

        # --- sacrificed tomography pairs (X(x)X, Y(x)Y, Z(x)Z correlators)
        if n_tomo:
            eZ, eX, eY = qber(q)
            for b, e in zip("ZXY", (eZ, eX, eY)):
                n = n_tomo // 3
                p = e * (1 - m_ro) + (1 - e) * m_ro
                obs["tomo"][b] = (n, int(rng.binomial(n, p)))

        # --- sacrificed one-round probes (open-loop distimation)
        if n_probe:
            for f in PROBE_FRAMES:
                n = n_probe // 6
                _, p = distill_round(q, f, noise_true)
                obs["probes"].append((f, n, int(rng.binomial(n, p))))

        # --- productive recurrence protocol
        pool = n_prod
        qq = q
        for f in a.frames:
            n_att = pool // 2
            qq, p = distill_round(qq, f, noise_true, a.twirl)
            s = int(rng.binomial(n_att, p)) if n_att else 0
            obs["heralds"].append((n_att, s))
            pool = s
        n_out = pool if plan.deliver else 0
        # certification: a fraction of the delivered pairs is measured, each pair in a Pauli basis drawn
        # uniformly at random (Z, X or Y correlator). When the policy abstains, the withheld pairs are
        # measured instead: they would be discarded anyway, so this costs nothing and keeps data flowing.
        cfrac = policy.cfg.extra.get("certify", 0.0) if hasattr(policy, "cfg") else 0.0
        if cfrac and pool > 0:
            n_cert = int(round(cfrac * n_out)) if plan.deliver else pool
            if n_cert:
                eZ, eX, eY = qber(qq)
                alloc = rng.multinomial(n_cert, [1 / 3, 1 / 3, 1 / 3])
                cnt = {}
                for b, e, nb in zip("ZXY", (eZ, eX, eY), alloc):
                    pp = (1 - e) * (1 - m_ro) + e * m_ro
                    cnt[b] = (int(nb), int(rng.binomial(nb, pp)) if nb else 0)
                obs["cert"] = {"counts": cnt, "F_pred": rec["F_pred"][t], "depth": a.depth}
                if plan.deliver:
                    n_out -= n_cert
                    rec["overhead"][t] += n_cert / N
        rec["abstain"][t] = float(not plan.deliver)
        rec["u1"][t] = undetected_error(a.frames[0]) if a.depth else -1
        F_out = qq[0]
        ok = F_out >= F_target
        rec["goodput"][t] = n_out * ok / N
        rec["yield"][t] = n_out / N
        rec["F_out"][t] = F_out
        rec["depth"][t] = a.depth
        rec["violation"][t] = float((not ok) and n_out > 0)
        rec["n_out"][t] = n_out
        rec["overhead"][t] += (n_tomo + n_probe) / N

        policy.observe(obs)
        est = policy.estimate()
        rec["est_err"][t] = np.nan if est is None else 0.5 * np.abs(est - q).sum()
        for u, lab in ((1, "X"), (2, "Z"), (3, "Y")):     # error of x_u = F + e_u per direction
            rec["xerr_" + lab][t] = np.nan if est is None else abs((est[0] + est[u]) - (q[0] + q[u]))
    return rec


def violation_stats(rec) -> dict:
    """Three violation rates of a run: per epoch (all epochs, the paper's default), among epochs that
    delivered pairs, and per delivered pair (as in the discrete-event simulations)."""
    v = np.asarray(rec["violation"], float)
    n = np.asarray(rec["n_out"], float)
    d = n > 0
    # runs that never deliver have no delivering-epoch rate (NaN); pool across runs with n_deliv / n_viol
    return {"viol_deliv": float(v[d].mean()) if d.any() else float("nan"),
            "viol_pair": float((v * n).sum() / n.sum()) if n.sum() > 0 else float("nan"),
            "deliv_frac": float(d.mean()), "n_deliv": int(d.sum()), "n_viol": int(v.sum()),
            "pairs_out": float(n.sum()), "pairs_bad": float((v * n).sum())}
