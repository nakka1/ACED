"""ACED and baseline decision policies.

Every policy answers, once per epoch, "which recurrence protocol do I run on
this epoch's raw pairs, and how many pairs do I sacrifice for estimation?".

ACED = particle filter fed by the heralds of the productive protocol itself
       (zero sacrificed pairs) + Bayes-optimal choice of frames and depth.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .bell import LocalNoise, undetected_error, IDX
from .filter import ParticleFilter
from .planner import ACTION_SPACES, Action, evaluate_actions, evaluate_actions_fast_full


@dataclass
class PolicyConfig:
    name: str
    kind: str                     # fixed | static | adaptive | oracle | distimator
    space: str = "full"           # full | dejmps | bbpssw
    rmax: int = 3
    fixed_action: Action | None = None
    use_heralds: bool = False
    tomo_frac: float = 0.0
    probe_frac: float = 0.0
    planner: str = "bayes"        # bayes | thompson | chance
    delta: float = 0.1            # chance-constraint risk level
    pf_particles: int = 1000
    pf_step: float | None = None   # None -> self-tuning drift rate
    pf_rejuvenate: float = 0.01
    n_plan: int = 128
    device_range: float | None = None   # e.g. 2.5 -> self-calibrating device noise in [1/2.5, 2.5] x nominal
    pf_temper: float = 1.0              # power-posterior exponent for the likelihood
    extra: dict = field(default_factory=dict)


@dataclass
class Plan:
    action: Action
    tomo_frac: float = 0.0
    probe_frac: float = 0.0
    deliver: bool = True      # False: run the rounds for their heralds but withhold the output (abstention)


# frames used by dedicated probes: leave Z, X, Y undetected respectively
def _probe_frames():
    from .bell import N_FRAMES
    out = []
    for target in ("Z", "X", "Y"):
        out.append(next(f for f in range(N_FRAMES) if undetected_error(f) == IDX[target]))
    return tuple(out)


PROBE_FRAMES = _probe_frames()


class Policy:
    def __init__(self, cfg: PolicyConfig, noise: LocalNoise, F_target: float, rng):
        self.cfg = cfg
        self.noise = noise
        self.F_target = F_target
        self.rng = rng
        self.actions = ACTION_SPACES[cfg.space](cfg.rmax)
        self.pf = None
        if cfg.kind == "adaptive" and cfg.extra.get("filter") == "ekf":
            from .gaussfilter import GaussianFilter
            self.pf = GaussianFilter(noise, step=cfg.pf_step or 0.05, rng=rng)
        elif cfg.kind == "adaptive":
            self.pf = ParticleFilter(noise, cfg.pf_particles, cfg.pf_step, cfg.pf_rejuvenate, rng,
                                     device_range=cfg.device_range, temper=cfg.pf_temper,
                                     device_floor=bool(cfg.extra.get("device_floor", False)),
                                     frame_dev_max=float(cfg.extra.get("frame_dev_max", 0.0)))
        self._frozen = cfg.fixed_action
        self.q_true_now = None     # set by simulator; only read by oracle/static
        self._window = []          # distimator: recent probe counts
        self._q_hat = None

    # ----------------------------------------------------------- utilities
    def _tables(self, Q, noise=None):
        noise = self.noise if noise is None else noise
        if self.cfg.space == "full":
            return evaluate_actions_fast_full(Q, self.cfg.rmax, noise)
        return evaluate_actions(Q, self.actions, noise)

    def _best_for_states(self, Q, planner="bayes", noise=None, mask=None):
        F, Y = self._tables(Q, noise)
        j = self._choose(F, Y, planner, Q.shape[0]) if mask is None else self._choose_masked(F, Y, planner, mask)
        # predictive diagnostics of the chosen action (for calibration analysis)
        self.last_pok = float((F[:, j] >= self.F_target).mean())
        self.last_Fpred = float(F[:, j].mean())
        self.last_Fsd = float(F[:, j].std())
        return self.actions[j]

    def _choose(self, F, Y, planner, K):
        return self._choose_masked(F, Y, planner, None, K)

    @staticmethod
    def _wilson_lower(p, n, z):
        """Wilson score lower bound for a binomial proportion p estimated from n samples."""
        den = 1 + z * z / n
        centre = p + z * z / (2 * n)
        half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
        return (centre - half) / den

    def _choose_masked(self, F, Y, planner, mask, K=None):
        """Decision rule, optionally restricted to allowed actions (mask), e.g. when an
        estimation schedule fixes the first-round frame.  Sets self.last_feasible."""
        allowed = np.ones(F.shape[1], bool) if mask is None else mask
        margin = self.cfg.extra.get("plan_margin", 0.0) + getattr(self, "cert_margin", 0.0)
        ok = (F >= self.F_target + margin) & allowed[None, :]
        Fm = np.where(allowed, F.mean(axis=0), -np.inf)
        self.last_feasible = True
        if planner == "thompson":
            k = self.rng.integers(F.shape[0])
            g = (Y * ok)[k]
            if g.max() > 0:
                return int(np.argmax(g))
            return int(np.argmax(np.where(allowed, F[k], -np.inf)))
        if planner == "chance":
            p_ok = ok.mean(axis=0)
            z = self.cfg.extra.get("lcb_z")
            # optional conservative rule: require a lower confidence bound on P_ok to clear 1 - delta
            p_test = self._wilson_lower(p_ok, F.shape[0], z) if z else p_ok
            feas = (p_test >= 1 - self.cfg.delta) & allowed
            if feas.any():
                return int(np.argmax(np.where(feas, Y.mean(axis=0), -1)))
            # nothing is safe enough: take the action most likely to meet F* (ties -> higher yield);
            # if no sampled state meets F* for any action, take the highest expected fidelity.
            self.last_feasible = False
            best = p_ok[allowed].max()
            if best <= 0:
                return int(np.argmax(Fm))
            return int(np.argmax(np.where(allowed & (p_ok >= best - 1e-12), Y.mean(axis=0), -1)))
        eg = (Y * ok).mean(axis=0)
        if eg.max() > 0:
            return int(np.argmax(eg))
        self.last_feasible = False
        return int(np.argmax(Fm))

    def _first_frame_mask(self, t):
        fs = PROBE_FRAMES[t % 3]
        return np.array([a.depth >= 1 and a.frames[0] == fs for a in self.actions])

    # ----------------------------------------------------------- interface
    def plan(self, t: int) -> Plan:
        c = self.cfg
        if c.kind == "fixed":
            return Plan(c.fixed_action)
        if c.kind == "static":
            if self._frozen is None:
                self._frozen = self._best_for_states(self.q_true_now[None, :])
            return Plan(self._frozen)
        if c.kind == "oracle":
            return Plan(self._best_for_states(self.q_true_now[None, :]))
        if c.kind == "distimator":
            # Disti-Mator-style: dedicated one-round probes in the three frames,
            # closed-form inversion over a sliding window, plug-in decision.
            if self._q_hat is None:
                return Plan(self._safe_default(), 0.0, c.probe_frac)
            return Plan(self._best_for_states(self._q_hat[None, :]), 0.0, c.probe_frac)
        if c.kind == "depthrule":
            # simple adaptive baseline: point estimate from a small tomography sample (exponentially
            # forgotten), then the shallowest DEJMPS schedule whose predicted fidelity clears F* + margin
            from .planner import dejmps_actions
            from .bell import run_protocol
            acts = dejmps_actions(c.rmax)
            if self._q_hat is None:
                return Plan(acts[-1], c.tomo_frac)
            margin = c.extra.get("margin", 0.01)
            if c.extra.get("all_frames"):
                # exploratory variant: plug-in choice over all frame sequences, highest yield among the actions
                # whose predicted fidelity clears F* + margin, else the highest predicted fidelity
                F, Y = self._tables(self._q_hat[None, :])
                ok = F[0] >= self.F_target + margin
                j = int(np.argmax(np.where(ok, Y[0], -1.0))) if ok.any() else int(np.argmax(F[0]))
                return Plan(self.actions[j], c.tomo_frac)
            for a_ in acts:
                F_, _ = self._protocol_F(a_)
                if F_ >= self.F_target + margin:
                    return Plan(a_, c.tomo_frac)
            return Plan(acts[-1], c.tomo_frac)
        if c.kind == "distimator_inband":
            # distimation inside the productive protocol: the first-round frame cycles through the
            # three undetected errors so that its heralds identify the state (sliding-window
            # closed-form inversion); the rest of the protocol is planned for the point estimate.
            mask = self._first_frame_mask(t)
            if self._q_hat is None:
                from .bell import DEJMPS_FRAME
                return Plan(Action((PROBE_FRAMES[t % 3], 0, DEJMPS_FRAME)[: c.rmax]))
            return Plan(self._best_for_states(self._q_hat[None, :], "bayes", mask=mask))
        # adaptive
        if t > 0:
            self.pf.predict()
        Q, nz = self.pf.sample_with_noise(c.n_plan, self.rng)
        mask = self._first_frame_mask(t) if c.extra.get("cycle_first_frame") else None
        cov = c.extra.get("coverage_every")
        if cov and t % cov == 0:
            # minimum frame coverage: every `cov` epochs the first round uses the next undetected error
            fs = PROBE_FRAMES[(t // cov) % 3]
            mask = np.array([a_.depth >= 1 and a_.frames[0] == fs for a_ in self.actions])
        md = c.extra.get("min_depth")
        if md:
            deep = np.array([a_.depth >= md for a_ in self.actions])
            mask = deep if mask is None else (mask & deep)
        a = self._best_for_states(Q, c.planner, nz, mask=mask)
        tomo = c.tomo_frac
        every = c.extra.get("tomo_every")
        if every:
            tomo = c.extra.get("tomo_burst", 0.1) if t % every == 0 else 0.0
        deliver = not (c.extra.get("abstain") and not getattr(self, "last_feasible", True))
        if getattr(self, "cert_block", False):
            deliver = False
        return Plan(a, tomo, c.probe_frac, deliver)

    def _protocol_F(self, a):
        from .bell import distill_round
        q = self._q_hat
        for r, f in enumerate(a.frames):
            q, _ = distill_round(q, f, self.noise, a.twirl, level=r)
        return float(q[0]), None

    def _depthrule_update(self, tomo):
        lam = self.cfg.extra.get("forget", 0.9)
        m = 2 * self.noise.pm * (1 - self.noise.pm)
        acc = getattr(self, "_dr_acc", {b: [0.0, 0.0] for b in "ZXY"})
        for b, (n, k) in tomo.items():
            acc[b][0] = lam * acc[b][0] + n
            acc[b][1] = lam * acc[b][1] + k
        self._dr_acc = acc
        if min(acc[b][0] for b in "ZXY") <= 0:
            return
        e = {b: float(np.clip((acc[b][1] / acc[b][0] - m) / (1 - 2 * m), 0, 0.5)) for b in "ZXY"}
        qX = (e["Z"] + e["Y"] - e["X"]) / 2
        qY = (e["Z"] + e["X"] - e["Y"]) / 2
        qZ = (e["X"] + e["Y"] - e["Z"]) / 2
        q = np.clip(np.array([1 - qX - qY - qZ, qX, qZ, qY]), 1e-6, 1)
        self._q_hat = q / q.sum()

    def set_idle(self, px, py, pz):
        """Update the memory-ageing part of the device model (from observed
        waiting times -- operational data any controller has)."""
        from dataclasses import replace as _r
        self.noise = _r(self.noise, idle_x=px, idle_y=py, idle_z=pz)
        if self.pf is not None:
            self.pf.noise = self.noise

    def set_idle_profile(self, levels, final):
        """Per-level storage-time model: levels[r] and final are (px, py, pz)."""
        from dataclasses import replace as _r
        self.noise = _r(self.noise, idle_levels=tuple(tuple(x) for x in levels), final_idle=tuple(final))
        if self.pf is not None:
            self.pf.noise = self.noise

    def _safe_default(self):
        from .bell import DEJMPS_FRAME
        return Action((DEJMPS_FRAME, 0, DEJMPS_FRAME)[: self.cfg.rmax])

    def _distimator_update(self, probes):
        from .bell import undetected_error, LABELS
        from .theory import invert_heralds
        W = self.cfg.extra.get("window", 10)
        self._window.append(probes)
        self._window = self._window[-W:]
        tot = {}
        for pr in self._window:
            for f, n, s in pr:
                a = tot.setdefault(f, [0, 0])
                a[0] += n
                a[1] += s
        if len(tot) < 3:
            return
        p_by = {LABELS[undetected_error(f)]: s / n for f, (n, s) in tot.items() if n > 0}
        q = np.clip(invert_heralds(p_by, self.noise), 1e-6, 1)
        self._q_hat = q / q.sum()

    def observe(self, obs: dict):
        if obs.get("cert"):
            self._certify(obs["cert"])
        if self.cfg.kind == "depthrule":
            if obs.get("tomo"):
                self._depthrule_update(obs["tomo"])
            return
        if self.cfg.kind == "distimator_inband":
            a = obs.get("action")
            if a is not None and a.depth >= 1 and obs.get("heralds") and obs["heralds"][0][0] > 0:
                n, s = obs["heralds"][0]
                self._distimator_update([(a.frames[0], n, s)])
            return
        if self.cfg.kind == "distimator":
            if obs.get("probes"):
                self._distimator_update(obs["probes"])
            return
        mem = self.cfg.extra.get("memory_model")
        if mem is not None and obs.get("storage_s") is not None:
            from .bell import memory_idle_channel
            st = obs["storage_s"]
            levels = [memory_idle_channel(t, *mem) for t in st["levels"]]
            self.set_idle_profile(levels, memory_idle_channel(st["final"], *mem))
        elif mem is not None and obs.get("mean_wait_s") is not None:
            from .bell import memory_idle_channel
            self.set_idle(*memory_idle_channel(obs["mean_wait_s"], *mem))
        if self.pf is None:
            return
        delay = self.cfg.extra.get("plan_delay", 0)
        if delay:
            # control latency: the data of epoch t reach the filter only after the plan of epoch t+delay
            self._obs_buf = getattr(self, "_obs_buf", []) + [obs]
            if len(self._obs_buf) <= delay:
                return
            obs = self._obs_buf.pop(0)
        if obs.get("tomo"):
            self.pf.update_tomography(obs["tomo"])
        if obs.get("probes"):
            self.pf.update_probes(obs["probes"])
        if self.cfg.use_heralds and obs.get("heralds"):
            a = obs["action"]
            self.pf.update_heralds(a.frames, a.twirl, obs["heralds"])
        if self.cfg.use_heralds and obs.get("herald_groups"):
            self.pf.update_herald_groups(obs["herald_groups"])

    def _certify(self, cert):
        """Closed loop on the delivered fidelity: sacrificed delivered pairs estimate the offset between
        the true and the predicted fidelity (unbiased per-pair estimator (3 pass_b - 1)/2 with a random
        basis b, corrected for readout flips); a lower confidence bound on the shortfall becomes a
        planning margin. Exponential forgetting tracks slow changes of the device."""
        pm = self.noise.pm
        if self.pf is not None and getattr(self.pf, "dev", None) is not None:
            pm = float(min(0.5, pm * self.pf.device_estimate()[1]))      # posterior readout estimate
        m = 2 * pm * (1 - pm)
        n = sum(v[0] for v in cert["counts"].values())
        if n == 0 or not np.isfinite(cert["F_pred"]):
            return
        passes = sum(v[1] for v in cert["counts"].values())
        # each pair is measured in a uniformly random basis, so E[pass] = (1 + 2F)/3 after readout correction
        pr = (passes / n - m) / (1 - 2 * m)
        F_hat = (3 * pr - 1) / 2
        lam = self.cfg.extra.get("certify_forget", 0.999)
        self._cs = getattr(self, "_cs", 0.0) * lam + n * (F_hat - cert["F_pred"])
        self._cn = getattr(self, "_cn", 0.0) * lam + n
        self._cp = getattr(self, "_cp", 0.0) * lam + passes
        if self._cn >= self.cfg.extra.get("certify_min", 30):
            mu = self._cs / self._cn
            pbar = min(max(self._cp / self._cn, 0.5), 1 - 1e-3)
            # per-pair variance of the estimator (3 pass - 1)/2: (9/4) p (1 - p), readout-corrected
            se = np.sqrt(2.25 * pbar * (1 - pbar) / self._cn) / (1 - 2 * m)
            # the cap keeps some action feasible (F* + margin < 1), so the loop cannot lock itself out
            cap = min(0.05, 0.5 * (1 - self.F_target))
            z = self.cfg.extra.get("certify_z", 1.0)
            if self.cfg.extra.get("certify_mode", "bound") == "detect":
                # detect-then-correct: apply the measured shortfall only once it is significant (z standard
                # errors), so an exact model is not penalized by a permanent statistical margin
                need = -mu if -mu > z * se else 0.0
                block = (-mu - z * se) > cap
            else:
                need = -mu + z * se
                block = need > cap
            self.cert_margin = float(np.clip(need, 0.0, cap))
            # the certified shortfall exceeds what any margin can absorb: stop delivering until it recovers
            self.cert_block = bool(block)

    def estimate(self):
        if self.cfg.kind in ("distimator", "distimator_inband", "depthrule"):
            return self._q_hat
        return None if self.pf is None else self.pf.mean()
