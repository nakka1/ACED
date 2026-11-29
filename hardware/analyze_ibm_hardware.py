"""Analysis of an ACED hardware run (works on real-device or dry-run files).

1. Herald model: fit an effective device model (2 parameters) on calibration
   states only; predict herald probabilities of held-out states.
2. Proposition 2 on hardware: states with the same x_u = F + e_u must give the
   same herald probability for the frame leaving u undetected, whatever the
   other error weights are.
3. Estimation of hidden states from resampled hardware shots (particle filter
   and closed-form inversion).
4. Output fidelity after one round, corrected with the Bell-measurement
   assignment matrix, vs. the model.
Usage: python hardware/analyze_ibm_hardware.py results/ibm_hw_<...>.json
"""
from __future__ import annotations

import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from aced.bell import IDX, LABELS, LocalNoise, distill_round, undetected_error  # noqa: E402
from aced.filter import ParticleFilter  # noqa: E402
from aced.theory import herald_bias, invert_heralds  # noqa: E402

CAL_STATES = [[0.90, 0.1 / 3, 0.1 / 3, 0.1 / 3], [0.88, 0.01, 0.10, 0.01], [0.87, 0.10, 0.02, 0.01]]
TEST_STATES = [[0.86, 0.02, 0.02, 0.10], [0.84, 0.06, 0.08, 0.02], [0.95, 0.02, 0.02, 0.01],
               [0.75, 0.05, 0.15, 0.05], [0.80, 0.12, 0.03, 0.05], [0.92, 0.01, 0.03, 0.04]]


def _bits(b):
    b = b.replace(" ", "")
    return int(b[-1]), int(b[-2]), (int(b[-3]) if len(b) >= 3 else None), (int(b[-4]) if len(b) >= 4 else None)


class HardwareData:
    def __init__(self, path=None, raw=None):
        self.raw = raw if raw is not None else json.loads(Path(path).read_text())
        self.tab = {}                       # (e1, e2, f) -> dict(n, s, out_counts[4] over successes)
        for r in self.raw["herald"]:
            n = s = 0
            out = np.zeros(4)
            for b, c in r["counts"].items():
                c0, c1, zb, xb = _bits(b)
                n += c
                if c0 == c1:
                    s += c
                    out[xb | (zb << 1)] += c
            self.tab[(r["e1"], r["e2"], r["frame"])] = {"n": n, "s": s, "out": out}
        A = np.zeros((4, 4))
        for r in self.raw["bell_cal"]:
            j = LABELS.index(r["label"])
            tot = sum(r["counts"].values())
            for b, c in r["counts"].items():
                _, _, zb, xb = _bits(b)
                A[xb | (zb << 1), j] += c / tot
        self.A = A                           # A[measured, prepared]

    def p_succ(self, q, f):
        return sum(q[LABELS.index(a)] * q[LABELS.index(b)] * self.tab[(a, b, f)]["s"] / self.tab[(a, b, f)]["n"]
                   for a in LABELS for b in LABELS)

    def p_succ_se(self, q, f):
        var = 0.0
        for a in LABELS:
            for b in LABELS:
                d = self.tab[(a, b, f)]
                p = d["s"] / d["n"]
                var += (q[LABELS.index(a)] * q[LABELS.index(b)]) ** 2 * p * (1 - p) / d["n"]
        return float(np.sqrt(var))

    def p_succ_diff_se(self, qa, qb, f):
        """SE of p_succ(qa) - p_succ(qb): both reuse the same pattern data, so the
        weights enter as a difference (independent binomials per pattern)."""
        var = 0.0
        for a in LABELS:
            for b in LABELS:
                d = self.tab[(a, b, f)]
                p = d["s"] / d["n"]
                w = qa[LABELS.index(a)] * qa[LABELS.index(b)] - qb[LABELS.index(a)] * qb[LABELS.index(b)]
                var += w ** 2 * p * (1 - p) / d["n"]
        return float(np.sqrt(var))

    def pattern_test(self, f):
        """Proposition 2 at the level of input Pauli patterns: for state-independent
        Pauli noise the herald of pattern (a, b) depends only on whether a and b have
        the same rotated x-bit (both in {I, u} or both detected).  Returns pooled
        probabilities, the parity bias beta_f and chi-square homogeneity tests."""
        from scipy.stats import chi2
        u = LABELS[undetected_error(f)]
        even = {True: [], False: []}
        for a in LABELS:
            for b in LABELS:
                d = self.tab[(a, b, f)]
                even[(a in ("I", u)) == (b in ("I", u))].append((a + b, d["n"], d["s"]))
        out = {"frame": f, "undetected": u}
        for key, grp in (("even", even[True]), ("odd", even[False])):
            n = np.array([g[1] for g in grp], float)
            k = np.array([g[2] for g in grp], float)
            p0 = k.sum() / n.sum()
            exp1, exp0 = n * p0, n * (1 - p0)
            chi = float(np.sum((k - exp1) ** 2 / np.maximum(exp1, 1e-9) + ((n - k) - exp0) ** 2 / np.maximum(exp0, 1e-9)))
            out[key] = {"p_pooled": float(p0), "chi2": chi, "dof": len(grp) - 1,
                        "p_value": float(chi2.sf(chi, len(grp) - 1)),
                        "max_dev": float(np.max(np.abs(k / n - p0))),
                        "patterns": {g[0]: g[2] / g[1] for g in grp}}
        out["beta"] = out["even"]["p_pooled"] - out["odd"]["p_pooled"]     # = 1 - 2 phi
        out["beta_se"] = float(np.sqrt(sum(out[k]["p_pooled"] * (1 - out[k]["p_pooled"]) /
                                           sum(g[1] for g in even[k == "even"]) for k in ("even", "odd"))))
        return out

    def output_dist(self, q, f, correct=True):
        out = np.zeros(4)
        for a in LABELS:
            for b in LABELS:
                d = self.tab[(a, b, f)]
                if d["s"]:
                    out += q[LABELS.index(a)] * q[LABELS.index(b)] * d["out"] / d["n"]
        out = out / out.sum()
        if correct:
            out = np.linalg.solve(self.A, out)
            out = np.clip(out, 0, None)
            out /= out.sum()
        return out

    def sample_heralds(self, q, f, n, rng):
        """Resample real shots: pattern ~ q (x) q, then a recorded shot of that pattern."""
        w = np.array([q[LABELS.index(a)] * q[LABELS.index(b)] for a in LABELS for b in LABELS])
        pats = [(a, b) for a in LABELS for b in LABELS]
        idx = rng.choice(16, size=n, p=w / w.sum())
        s = 0
        for k in np.bincount(idx, minlength=16).nonzero()[0]:
            cnt = int((idx == k).sum())
            d = self.tab[(pats[k][0], pats[k][1], f)]
            s += rng.hypergeometric(d["s"], d["n"] - d["s"], min(cnt, d["n"])) if cnt <= d["n"] else \
                rng.binomial(cnt, d["s"] / d["n"])
        return s


def resampled(raw, rng):
    """Parametric bootstrap of a run: every circuit's counts redrawn from a multinomial
    with the observed frequencies and the same number of shots."""
    out = dict(raw)
    for key in ("herald", "bell_cal"):
        recs = []
        for r in raw[key]:
            ks = list(r["counts"])
            c = np.array([r["counts"][k] for k in ks], float)
            draw = rng.multinomial(int(c.sum()), c / c.sum())
            recs.append({**r, "counts": {k: int(v) for k, v in zip(ks, draw) if v}})
        out[key] = recs
    return out


def split_raw(raw, rng):
    """Random partition of every circuit's shots into two halves (multivariate hypergeometric).
    Shots are i.i.d., so the two halves are independent samples of the same circuits."""
    a, b = dict(raw), dict(raw)
    for key in ("herald", "bell_cal"):
        ra, rb = [], []
        for r in raw[key]:
            ks = list(r["counts"])
            c = np.array([r["counts"][k] for k in ks], dtype=np.int64)
            da = rng.multivariate_hypergeometric(c, int(c.sum()) // 2)
            ra.append({**r, "counts": {k: int(v) for k, v in zip(ks, da) if v}})
            rb.append({**r, "counts": {k: int(v) for k, v in zip(ks, c - da) if v}})
        a[key], b[key] = ra, rb
    return a, b


def fit_effective(hw, p1):
    def model(q, f, x):
        return float(distill_round(np.array(q), f, LocalNoise(p1=p1, p2=abs(x[0]), pm=abs(x[1])))[1])
    calpts = [(q, f, hw.p_succ(q, f)) for q in CAL_STATES for f in range(6)]
    fit = minimize(lambda x: sum((model(q, f, x) - m) ** 2 for q, f, m in calpts), x0=[0.02, 0.02],
                   method="Nelder-Mead", options={"xatol": 1e-7, "fatol": 1e-14})
    return LocalNoise(p1=p1, p2=float(abs(fit.x[0])), pm=float(abs(fit.x[1])))


def split_sample_tests(hw, p1, n_splits=50, seed=11):
    """Held-out tests on shots not used for fitting: the device model (herald fit) and the per-frame
    parity biases are estimated on one half of every circuit's shots and tested on the other half."""
    rng = np.random.default_rng(seed)
    srng = np.random.default_rng(seed + 1)
    coll_states = [srng.dirichlet([12, 1, 1, 1]) for _ in range(200)]
    out = []
    for _ in range(n_splits):
        ra, rb = split_raw(hw.raw, rng)
        ha, hb = HardwareData(raw=ra), HardwareData(raw=rb)
        eff = fit_effective(ha, p1)
        z = [(hb.p_succ(q, f) - float(distill_round(np.array(q), f, eff)[1])) / hb.p_succ_se(q, f)
             for q in TEST_STATES for f in range(6)]
        betas = [ha.pattern_test(f)["beta"] for f in range(6)]
        zc = []
        for q in coll_states:
            for f in range(6):
                x = q[0] + q[undetected_error(f)]
                zc.append((hb.p_succ(q, f) - 0.5 * (1 + betas[f] * (2 * x - 1) ** 2)) / hb.p_succ_se(q, f))
        out.append({"z_test_rms": float(np.sqrt(np.mean(np.square(z)))),
                    "z_collapse_rms": float(np.sqrt(np.mean(np.square(zc))))})
    med = lambda k: float(np.median([o[k] for o in out]))
    return {"n_splits": n_splits, "z_test_rms_median": med("z_test_rms"),
            "z_collapse_rms_median": med("z_collapse_rms"),
            "z_test_rms_q": np.quantile([o["z_test_rms"] for o in out], [0.1, 0.9]).tolist(),
            "z_collapse_rms_q": np.quantile([o["z_collapse_rms"] for o in out], [0.1, 0.9]).tolist()}


def fidelity_stats(hw, eff, states):
    """Delivered fidelity (assignment-corrected) vs the herald-fitted model, and partner-frame
    differences, for the given states."""
    from aced.theory import partner_frame
    res = {"diff": [], "partner": {}}
    for q in states:
        meas = {f: hw.output_dist(np.array(q), f)[0] for f in range(6)}
        for f in range(6):
            res["diff"].append(meas[f] - float(distill_round(np.array(q), f, eff)[0][0]))
        for f in range(6):
            g = partner_frame(f)
            if f < g:
                res["partner"].setdefault(f"{f}-{g}", []).append(meas[f] - meas[g])
    res["mean_diff"] = float(np.mean(res["diff"]))
    res["partner_mean"] = {k: float(np.mean(v)) for k, v in res["partner"].items()}
    return res


def frame_for(label):
    return next(f for f in range(6) if undetected_error(f) == IDX[label])


def main(path):
    hw = HardwareData(path)
    cal = hw.raw["calibration"]
    p1 = float(np.nanmean([v for v in cal["sx"].values() if v is not None])) if cal.get("sx") else 0.0

    def model(q, f, x):
        return float(distill_round(np.array(q), f, LocalNoise(p1=p1, p2=abs(x[0]), pm=abs(x[1])))[1])

    calpts = [(q, f, hw.p_succ(q, f)) for q in CAL_STATES for f in range(6)]
    fit = minimize(lambda x: sum((model(q, f, x) - m) ** 2 for q, f, m in calpts), x0=[0.02, 0.02],
                   method="Nelder-Mead", options={"xatol": 1e-7, "fatol": 1e-14})
    eff = LocalNoise(p1=p1, p2=float(abs(fit.x[0])), pm=float(abs(fit.x[1])))
    rows = []
    for split, states in (("cal", CAL_STATES), ("test", TEST_STATES)):
        for q in states:
            for f in range(6):
                rows.append({"split": split, "q": q, "frame": f, "measured": hw.p_succ(q, f),
                             "se": hw.p_succ_se(q, f), "ideal": float(distill_round(np.array(q), f)[1]),
                             "fitted": float(distill_round(np.array(q), f, eff)[1])})
    test = [r for r in rows if r["split"] == "test"]
    z = [(r["measured"] - r["fitted"]) / r["se"] for r in test]

    # Proposition 2 on hardware: same x_u, different other weights
    rng = np.random.default_rng(0)
    prop2 = []
    for _ in range(60):
        u = rng.choice(["X", "Z", "Y"])
        F = rng.uniform(0.8, 0.93)
        eu = rng.uniform(0.0, 0.8 * (1 - F))
        rest = [l for l in ("X", "Z", "Y") if l != u]
        qa, qb = np.zeros(4), np.zeros(4)
        for qq in (qa, qb):
            qq[0], qq[IDX[u]] = F, eu
            w = rng.uniform(0, 1)
            qq[IDX[rest[0]]], qq[IDX[rest[1]]] = w * (1 - F - eu), (1 - w) * (1 - F - eu)
        f = frame_for(u)
        d = hw.p_succ(qa, f) - hw.p_succ(qb, f)
        se = hw.p_succ_diff_se(qa, qb, f)
        prop2.append({"dp": float(d), "se": float(se), "z": float(d / se) if se > 0 else 0.0,
                      "x_u": float(F + eu), "frame": int(f)})

    # pattern-level test and per-frame parity bias
    patterns = [hw.pattern_test(f) for f in range(6)]
    betas = np.array([pt["beta"] for pt in patterns])
    # collapse: random states, all frames, measured vs [1 + beta_f (2x_u - 1)^2] / 2
    collapse = []
    for _ in range(200):
        q = rng.dirichlet([12, 1, 1, 1])
        for f in range(6):
            x = q[0] + q[undetected_error(f)]
            pred = 0.5 * (1 + betas[f] * (2 * x - 1) ** 2)
            collapse.append({"x_u": float(x), "frame": f, "measured": hw.p_succ(q, f), "pred": float(pred),
                             "se": hw.p_succ_se(q, f)})

    # hidden-state estimation from resampled hardware shots
    est = []
    for q in TEST_STATES:
        q = np.array(q)
        for n in (500, 2000):
            heralds = [(frame_for(l), n, hw.sample_heralds(q, frame_for(l), n, rng)) for l in ("Z", "X", "Y")]
            q_inv = invert_heralds({l: s / n for (f, n_, s), l in zip(heralds, ("Z", "X", "Y"))}, eff)
            pf = ParticleFilter(eff, n_particles=6000, step=1e-3, rejuvenate=0.0, rng=np.random.default_rng(1))
            for _ in range(4):
                pf.update_probes([(f, n_ // 4, s // 4) for f, n_, s in heralds])
                pf.predict()
            est.append({"q": q.tolist(), "n_per_frame": n,
                        "td_pf": float(0.5 * np.abs(pf.mean() - q).sum()),
                        "td_inversion": float(0.5 * np.abs(np.clip(q_inv, 0, 1) / np.clip(q_inv, 0, 1).sum() - q).sum()),
                        "q_pf": pf.mean().tolist()})

    # output fidelity after one round
    fid = []
    for q in TEST_STATES:
        for f in range(6):
            meas = hw.output_dist(np.array(q), f)
            fid.append({"q": q, "frame": f, "F_meas_corrected": float(meas[0]),
                        "F_model": float(distill_round(np.array(q), f, eff)[0][0]),
                        "F_ideal": float(distill_round(np.array(q), f)[0][0])})

    # shot-noise uncertainty of the fidelity comparisons and of the frame biases (parametric bootstrap)
    base = fidelity_stats(hw, eff, TEST_STATES)
    brng = np.random.default_rng(7)
    boots = []
    for _ in range(200):
        hb = HardwareData(raw=resampled(hw.raw, brng))
        fs = fidelity_stats(hb, eff, TEST_STATES)
        boots.append({"mean_diff": fs["mean_diff"], "partner": fs["partner_mean"],
                      "beta": [hb.pattern_test(f)["beta"] for f in range(6)]})
    sd = lambda xs: float(np.std(xs, ddof=1))
    fid_summary = {"mean_diff": base["mean_diff"], "mean_diff_se": sd([b["mean_diff"] for b in boots]),
                   "partner_mean": base["partner_mean"],
                   "partner_se": {k: sd([b["partner"][k] for b in boots]) for k in base["partner_mean"]},
                   "beta_boot_se": [sd([b["beta"][f] for b in boots]) for f in range(6)]}
    bb = np.array([b["beta"] for b in boots])
    # frame dependence of beta: spread across frames vs its bootstrap distribution under the null
    spread = float(betas.max() - betas.min())
    fid_summary["beta_spread"] = spread
    fid_summary["beta_spread_z"] = spread / float(np.sqrt(2) * np.mean(fid_summary["beta_boot_se"]))
    # chi-square test that all six frames share one beta (inverse-variance weighted)
    from scipy.stats import chi2 as _chi2
    se_b = np.array([pt["beta_se"] for pt in patterns])
    wts = 1 / se_b ** 2
    bbar = float(np.sum(wts * betas) / np.sum(wts))
    chi_b = float(np.sum((betas - bbar) ** 2 * wts))
    fid_summary["beta_equal_chi2"] = chi_b
    fid_summary["beta_equal_p"] = float(_chi2.sf(chi_b, 5))
    # partners (same undetected error) share beta?
    from aced.theory import partner_frame
    pairs = sorted({tuple(sorted((f, partner_frame(f)))) for f in range(6)})
    fid_summary["beta_partner_z"] = {f"{a}-{b}": float((betas[a] - betas[b]) / np.hypot(se_b[a], se_b[b]))
                                     for a, b in pairs}
    fid_summary["beta_by_u"] = {patterns[a]["undetected"]: float((betas[a] + betas[b]) / 2) for a, b in pairs}
    # Lemma 1: partner-frame fidelity difference predicted by the fitted model (readout coupling only)
    pred = {}
    for q in TEST_STATES:
        for a, b in pairs:
            d = float(distill_round(np.array(q), a, eff)[0][0] - distill_round(np.array(q), b, eff)[0][0])
            pred.setdefault(f"{a}-{b}", []).append(d)
    fid_summary["partner_pred"] = {k: float(np.mean(v)) for k, v in pred.items()}
    fid_summary["partner_pred_absmax"] = float(max(abs(x) for v in pred.values() for x in v))

    out = {"source": str(path), "backend": hw.raw["backend"], "job_id": hw.raw["job_id"],
           "shots": hw.raw["shots"], "layout": hw.raw["layout"], "mean_2q_gates": hw.raw["mean_2q_gates"],
           "twirling": hw.raw.get("twirling"), "effective_noise": {"p1": p1, "p2": eff.p2, "pm": eff.pm},
           "rmse_test_fitted": float(np.sqrt(np.mean([(r["measured"] - r["fitted"]) ** 2 for r in test]))),
           "rmse_test_ideal": float(np.sqrt(np.mean([(r["measured"] - r["ideal"]) ** 2 for r in test]))),
           "z_test_rms": float(np.sqrt(np.mean(np.square(z)))), "z_test_max": float(np.max(np.abs(z))),
           "prop2_z_rms": float(np.sqrt(np.mean([p["z"] ** 2 for p in prop2]))),
           "prop2_z_max": float(np.max([abs(p["z"]) for p in prop2])),
           "prop2_absdp_max": float(np.max([abs(p["dp"]) for p in prop2])),
           "beta_frames": betas.tolist(), "beta_model": float(herald_bias(eff)),
           "pattern_maxdev": float(max(max(pt["even"]["max_dev"], pt["odd"]["max_dev"]) for pt in patterns)),
           "pattern_min_pvalue": float(min(min(pt["even"]["p_value"], pt["odd"]["p_value"]) for pt in patterns)),
           "collapse_rms": float(np.sqrt(np.mean([(c["measured"] - c["pred"]) ** 2 for c in collapse]))),
           "collapse_z_rms": float(np.sqrt(np.mean([((c["measured"] - c["pred"]) / c["se"]) ** 2 for c in collapse]))),
           "patterns": patterns, "collapse": collapse, "fidelity_summary": fid_summary,
           "bell_assignment_diag": np.diag(hw.A).tolist(),
           "split_sample": split_sample_tests(hw, p1),
           "rows": rows, "prop2": prop2, "estimation": est, "fidelity": fid}
    dst = ROOT / "results" / (Path(path).stem + "_analysis.json")
    dst.write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k not in ("rows", "prop2", "estimation", "fidelity",
                                                                 "patterns", "collapse", "fidelity_summary")},
                     indent=1))
    print("estimation (median trace distance):",
          {n: float(np.median([e["td_pf"] for e in est if e["n_per_frame"] == n])) for n in (500, 2000)})
    print("fidelity |meas-model| max:", max(abs(r["F_meas_corrected"] - r["F_model"]) for r in fid))
    print("fidelity summary:", json.dumps(fid_summary, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
