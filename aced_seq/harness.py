"""ACED running inside SeQUeNCe's discrete-event simulator (standalone, 2 nodes).

What SeQUeNCe provides (not ACED's model):
  * single-heralded entanglement generation through a middle BSM node:
    photon emission, fibre attenuation, detectors, heralding messages;
  * classical channels with propagation delay (every herald, pairing
    instruction and release travels as a message);
  * quantum memories with time-dependent Pauli decoherence and cutoff/expiry,
    so pairs age heterogeneously while waiting for partners;
  * the purification arithmetic itself (SeQUeNCe's DEJMPS_BDS, including its
    gate-failure and readout-error model), with the frame applied as a local
    Clifford relabelling (see bridge.py).
What the harness adds: the time-varying link (raw fidelity and anisotropic
Pauli errors injected into every generation attempt), a leader/follower
application that pools pairs by history and runs recurrence rounds with the
frame chosen by the policy, and an epoch clock that feeds heralds to the
policy and applies its decisions.

Roles: router_1 = leader (decides pairing/frames, records statistics),
router_0 = follower (executes its half on classical instruction).
"""
from __future__ import annotations

import copy
import json
import math
from collections import defaultdict, deque
from dataclasses import dataclass, field
from enum import Enum, auto

import numpy as np

from sequence.constants import SINGLE_HERALDED
from sequence.entanglement_management.generation import EntanglementGenerationA, EntanglementGenerationB
from sequence.entanglement_management.purification import DEJMPS_BDS
from sequence.kernel.event import Event
from sequence.kernel.process import Process
from sequence.message import Message
from sequence.network_management.reservation import Reservation
from sequence.protocol import Protocol
from sequence.resource_management import action_condition_set as acs
from sequence.resource_management.rule_manager import Rule
from sequence.topology.router_net_topo import RouterNetTopo

from aced.bell import DEJMPS_FRAME, qber
from aced.planner import Action
from .bridge import frame_round_via_sequence, seq_to_aced

PS = 1e12  # SeQUeNCe time unit: picoseconds


@dataclass
class SeqConfig:
    memories: int = 10               # memories per router
    distance_m: float = 5000.0       # router <-> BSM node (each side)
    attenuation: float = 0.0002      # dB/m (0.2 dB/km)
    coherence_time: float = 1.0      # s  (memory T; also cutoff)
    decoherence_errors: tuple = (1 / 3, 1 / 3, 1 / 3)   # X, Y, Z share of memory Pauli noise
    gate_fid: float = 0.99           # SeQUeNCe node gate fidelity (global-failure model)
    meas_fid: float = 0.99           # SeQUeNCe node readout fidelity
    detector_eff: float = 0.9
    frequency: float = 2e8
    epoch_s: float = 0.01            # decision period (s of simulated time)
    F_target: float = 0.95
    seed: int = 0
    extra: dict = field(default_factory=dict)

    def topology(self) -> dict:
        d_bsm = int(self.distance_m / 2e8 * PS)          # 5 us/km
        d_rr = int(2 * self.distance_m / 2e8 * PS)
        det = {"efficiency": self.detector_eff, "dark_count": 0, "time_resolution": 6,
               "count_rate": 1e11}
        mem = {"frequency": self.frequency, "coherence_time": self.coherence_time,
               "efficiency": 1, "fidelity": 0.9,
               "decoherence_errors": list(self.decoherence_errors)}
        routers = [{"name": f"router_{i}", "type": "QuantumRouter", "seed": 100 * self.seed + i,
                    "memo_size": self.memories, "template": "router_template",
                    "gate_fidelity": self.gate_fid, "measurement_fidelity": self.meas_fid}
                   for i in range(2)]
        bsm = "BSM_router_0_router_1"
        cch = []
        for a, b, dl in (("router_0", bsm, d_bsm), ("router_1", bsm, d_bsm), ("router_0", "router_1", d_rr)):
            cch.append({"source": a, "destination": b, "delay": dl})
            cch.append({"source": b, "destination": a, "delay": dl})
        return {
            "templates": {"router_template": {"MemoryArray": mem},
                          "bsm_template": {"encoding_type": "single_heralded",
                                           "SingleHeraldedBSM": {"detectors": [det, dict(det)]}}},
            "nodes": routers + [{"name": bsm, "type": "BSMNode", "seed": 100 * self.seed + 7,
                                 "template": "bsm_template"}],
            "qchannels": [{"source": f"router_{i}", "destination": bsm, "distance": self.distance_m,
                           "attenuation": self.attenuation} for i in range(2)],
            "cchannels": cch,
            "formalism": "bell_diagonal",
        }


# ---------------------------------------------------------------------------
# messages
# ---------------------------------------------------------------------------
class MsgType(Enum):
    PAIR = auto()      # leader -> follower: run your half of a round
    RES = auto()       # follower -> leader: my measurement result
    RELEASE = auto()   # leader -> follower: pair consumed (delivered / tomography / abort)


class ACEDMessage(Message):
    def __init__(self, msg_type, receiver, **kw):
        super().__init__(msg_type, receiver)
        self.protocol_type = "aced_coord"
        self.kw = kw


class Coordinator(Protocol):
    def __init__(self, owner, app):
        super().__init__(owner, "aced_coord", "aced_coord")
        self.app = app

    def received_message(self, src, msg):
        self.app.on_message(src, msg)
        return True

    def init(self):
        pass


# ---------------------------------------------------------------------------
# link drift injected into generation
# ---------------------------------------------------------------------------
class DriftingLink:
    """Raw pair state of the link, piecewise constant per epoch (ACED order I,X,Z,Y)."""

    def __init__(self, q_true: np.ndarray):
        self.q_true = q_true
        self.t = 0

    def raw_params(self):
        q = self.q_true[min(self.t, len(self.q_true) - 1)]
        F = float(q[0])
        e = np.array([q[1], q[3], q[2]])            # X, Y, Z
        e = e / e.sum() if e.sum() > 0 else np.ones(3) / 3
        return F, e.tolist()


def _drifting(action, link):
    def wrapped(memories_info, args):
        out = action(memories_info, args)
        prot = out[0]
        prot.raw_fidelity, prot.raw_epr_errors = link.raw_params()
        return out
    return wrapped


# ---------------------------------------------------------------------------
# applications
# ---------------------------------------------------------------------------
class _App:
    def __init__(self, harness, node):
        self.h = harness
        self.node = node
        self.rm = node.resource_manager
        self.mm = node.resource_manager.memory_manager
        self.tl = node.timeline
        self.coord = Coordinator(node, self)
        node.protocols.append(self.coord)
        node.set_app(self)

    def info(self, mem):
        return self.mm.get_info_by_memory(mem)

    def release(self, mem):
        self.rm.update(None, mem, "RAW")

    # interface expected by SeQUeNCe's node
    def get_reservation_result(self, *a):
        pass

    def get_other_reservation(self, *a):
        pass


class FollowerApp(_App):
    """router_0: executes its half of every instruction from the leader."""

    def __init__(self, harness, node):
        super().__init__(harness, node)
        self.pending = deque()

    def get_memory(self, info):
        if self.pending:
            self._retry()

    def _ready(self, name, remote):
        mem = self.tl.get_entity_by_name(name)
        inf = self.info(mem)
        return (mem, inf.state in ("ENTANGLED", "PURIFIED") and
                mem.entangled_memory.get("memo_id") == remote)

    def on_message(self, src, msg):
        self.pending.append(msg)
        self._retry()

    def _retry(self):
        for _ in range(len(self.pending)):
            msg = self.pending.popleft()
            if not self._handle(msg):
                self.pending.append(msg)

    def _handle(self, msg) -> bool:
        kw = msg.kw
        if msg.msg_type is MsgType.RELEASE:
            mem, ok = self._ready(kw["mem"], kw["remote"])
            if ok:
                self.release(mem)
                return True
            return self.tl.now() - kw["t"] > 5 * self.h.cc_rr   # stale: drop
        if msg.msg_type is MsgType.PAIR:
            kept, ok1 = self._ready(kw["kept"], kw["remote_kept"])
            meas, ok2 = self._ready(kw["meas"], kw["remote_meas"])
            if not (ok1 and ok2):
                if self.tl.now() - kw["t"] > 5 * self.h.cc_rr:
                    self.node.send_message("router_1", ACEDMessage(
                        MsgType.RES, "aced_coord", rid=kw["rid"], meas_res=None))
                    return True
                return False
            p1 = kw["p1"]
            my = 1 if self.node.get_generator().random() <= p1 else 0
            ok = my == kw["leader_res"]
            self.release(meas)
            if ok:
                kept.bds_decohere()
                self.rm.update(None, kept, "PURIFIED")
            else:
                self.release(kept)
            self.node.send_message("router_1", ACEDMessage(MsgType.RES, "aced_coord",
                                                           rid=kw["rid"], meas_res=my))
            return True
        return True


class LeaderApp(_App):
    """router_1: pools pairs by history, applies the policy's action, records data."""

    def __init__(self, harness, node, rng):
        super().__init__(harness, node)
        self.rng = rng
        self.pool = defaultdict(list)      # history -> [(name, token)]
        self.hist = {}
        self.token = defaultdict(int)
        self.inflight = {}
        self.rid = 0
        self.t_in = {}
        self.t_set = {}

    # ---------------------------------------------------------------- intake
    def get_memory(self, info):
        if info.state not in ("ENTANGLED", "PURIFIED") or info.remote_node != "router_0":
            return
        mem = info.memory
        self.token[mem.name] += 1
        if info.state == "ENTANGLED":
            self.hist[mem.name] = ()
            self.t_set[mem.name] = mem.generation_time      # emission time of the pair
            self.h.log_raw()
            if self.h.tomo_frac > 0 and self.rng.random() < self.h.tomo_frac:
                self._tomography(mem)
                return
        self._route(mem)

    def _route(self, mem):
        h = self.hist.get(mem.name, ())
        if self.h.mode == "target_oracle":
            if self.h.should_deliver(h, mem):
                self._deliver(mem)
                return
        else:
            frames = self.h.action.frames
            if h != tuple(frames[:len(h)]):
                # purified under a plan that is no longer current: the model's
                # prediction does not apply to it, so it is neither delivered
                # nor mixed with current-plan pairs.
                self._discard(mem)
                return
            if len(h) == len(frames):
                if self.h.deliver_ok:
                    self._deliver(mem)
                else:                       # abstention: rounds ran for their heralds, output withheld
                    self.h.ep["withheld"] = self.h.ep.get("withheld", 0) + 1
                    self._consume(mem, self.tl.get_entity_by_name(mem.entangled_memory["memo_id"]))
                return
        self.pool[h].append((mem.name, self.token[mem.name]))
        self.t_in[mem.name] = self.tl.now()
        self._try_pair(h)
        self._guard()

    def _guard(self):
        """Deadlock guard: never let waiting pairs occupy (almost) every memory."""
        waiting = [(self.t_in.get(n, 0), h, n, t) for h, items in self.pool.items() for n, t in items
                   if self._valid(n, t)[0]]
        if len(waiting) >= self.h.cfg.memories - 1:
            _, h, n, t = min(waiting)
            self.pool[h].remove((n, t))
            self._discard(self.tl.get_entity_by_name(n))

    def _valid(self, name, tok):
        mem = self.tl.get_entity_by_name(name)
        return (self.token[name] == tok and self.info(mem).state in ("ENTANGLED", "PURIFIED")
                and mem.entangled_memory.get("node_id") == "router_0"), mem

    def sweep(self):
        """Re-route pooled pairs after the action changed."""
        pools, self.pool = self.pool, defaultdict(list)
        for h, items in pools.items():
            for name, tok in items:
                ok, mem = self._valid(name, tok)
                if ok:
                    self._route(mem)

    def _try_pair(self, h):
        items = self.pool[h]
        items[:] = [(n, t) for n, t in items if self._valid(n, t)[0]]
        while len(items) >= 2:
            (n1, t1), (n2, t2) = items.pop(0), items.pop(0)
            now = self.tl.now()
            for n in (n1, n2):
                self.h.log_wait((now - self.t_in.get(n, now)) / PS, len(h))
                self.h.log_storage(len(h), (now - self.t_set.get(n, now)) / PS)
            self.t_set[n1] = now                         # kept pair's state is (re)defined now
            frame = self.h.next_frame(h)
            self._start_round(self.tl.get_entity_by_name(n1), self.tl.get_entity_by_name(n2), h, frame)

    # ----------------------------------------------------------------- round
    def _start_round(self, kept, meas, h, frame):
        tl = self.tl
        rk = tl.get_entity_by_name(kept.entangled_memory["memo_id"])
        rmeas = tl.get_entity_by_name(meas.entangled_memory["memo_id"])
        for m in (kept, meas, rk, rmeas):
            m.bds_decohere()
        helper = DEJMPS_BDS(self.node, "aced_math", kept, meas)
        helper.remote_node_name = "router_0"
        kk = [kept.qstate_key, rk.qstate_key]
        mk = [meas.qstate_key, rmeas.qstate_key]
        p, out = frame_round_via_sequence(helper, kk, mk, frame)
        tl.quantum_manager.set(kk, list(out))          # state if the round succeeds
        p1 = (1 + math.sqrt(max(2 * p - 1, 0.0))) / 2
        lead = 1 if self.node.get_generator().random() <= p1 else 0
        self.rid += 1
        self.inflight[self.rid] = dict(kept=kept, meas=meas, h=h, frame=frame, lead=lead)
        self.mm.update(kept, "OCCUPIED")
        self.mm.update(meas, "OCCUPIED")
        self.node.send_message("router_0", ACEDMessage(
            MsgType.PAIR, "aced_coord", rid=self.rid, kept=rk.name, meas=rmeas.name,
            remote_kept=kept.name, remote_meas=meas.name, p1=p1, leader_res=lead, t=tl.now()))

    def on_message(self, src, msg):
        if msg.msg_type is not MsgType.RES:
            return
        r = self.inflight.pop(msg.kw["rid"], None)
        if r is None:
            return
        kept, meas = r["kept"], r["meas"]
        alive = (self.info(kept).state == "OCCUPIED" and self.info(meas).state == "OCCUPIED")
        if msg.kw["meas_res"] is None or not alive:        # aborted / expired meanwhile
            for m in (kept, meas):
                if self.info(m).state == "OCCUPIED":
                    self.release(m)
            self.h.log_abort()
            return
        ok = msg.kw["meas_res"] == r["lead"]
        self.h.log_herald(r["h"] + (r["frame"],), ok)
        self.release(meas)
        if ok:
            self.hist[kept.name] = r["h"] + (r["frame"],)
            kept.bds_decohere()
            self.rm.update(None, kept, "PURIFIED")      # -> get_memory -> route
        else:
            self.release(kept)

    # --------------------------------------------------------------- consume
    def _true_state(self, mem):
        remote = self.tl.get_entity_by_name(mem.entangled_memory["memo_id"])
        mem.bds_decohere()
        remote.bds_decohere()
        return seq_to_aced(self.tl.quantum_manager.get(mem.qstate_key).state), remote

    def _consume(self, mem, remote):
        self.node.send_message("router_0", ACEDMessage(
            MsgType.RELEASE, "aced_coord", mem=remote.name, remote=mem.name, t=self.tl.now()))
        self.release(mem)

    def _discard(self, mem):
        remote = self.tl.get_entity_by_name(mem.entangled_memory["memo_id"])
        self.h.ep["discard"] += 1
        self._consume(mem, remote)

    def _deliver(self, mem):
        self.h.log_storage("final", (self.tl.now() - self.t_set.get(mem.name, self.tl.now())) / PS)
        q, remote = self._true_state(mem)
        self.h.log_delivery(q[0], len(self.hist.get(mem.name, ())))
        self._consume(mem, remote)

    def _tomography(self, mem):
        q, remote = self._true_state(mem)
        b = self.rng.integers(3)
        e = qber(q)[b]
        m = 2 * (1 - self.h.cfg.meas_fid) * self.h.cfg.meas_fid
        err = self.rng.random() < e * (1 - m) + (1 - e) * m
        self.h.log_tomo("ZXY"[b], err)
        self._consume(mem, remote)


# ---------------------------------------------------------------------------
# harness
# ---------------------------------------------------------------------------
class SeqHarness:
    """Runs one policy on one drifting link inside SeQUeNCe."""

    def __init__(self, cfg: SeqConfig, q_true: np.ndarray, policy, mode: str = "policy"):
        """mode: 'policy' (depth/frames from the policy) or 'target_oracle'
        (DEJMPS alternation, deliver when the *true* fidelity reaches F* --
        the behaviour of SeQUeNCe's native until-target purification)."""
        self.cfg = cfg
        self.policy = policy
        self.mode = mode
        EntanglementGenerationA.set_global_type(SINGLE_HERALDED)
        EntanglementGenerationB.set_global_type(SINGLE_HERALDED)
        self.topo = RouterNetTopo(copy.deepcopy(cfg.topology()))
        self.tl = self.topo.get_timeline()
        self.link = DriftingLink(q_true)
        self.T = len(q_true)
        routers = {r.name: r for r in self.topo.get_nodes_by_type(RouterNetTopo.QUANTUM_ROUTER)}
        self.r0, self.r1 = routers["router_0"], routers["router_1"]
        # SeQUeNCe 1.2.0's RouterNetTopo does not forward "gate_fidelity" /
        # "measurement_fidelity" from the config to QuantumRouter, so set them here.
        for r in (self.r0, self.r1):
            r.gate_fid, r.meas_fid = cfg.gate_fid, cfg.meas_fid
        self.cc_rr = int(2 * cfg.distance_m / 2e8 * PS)
        self.follower = FollowerApp(self, self.r0)
        self.leader = LeaderApp(self, self.r1, np.random.default_rng(10_000 + cfg.seed))
        self._install_generation_rules()
        self.action = Action(())
        self.tomo_frac = 0.0
        self.deliver_ok = True
        self.t = 0
        self.storage_ema = {}
        self.ep = self._new_epoch()
        self.records = []

    # ----------------------------------------------------------------- rules
    def _install_generation_rules(self):
        path = ["router_0", "router_1"]
        res = Reservation("router_0", "router_1", 0, int(1e20), self.cfg.memories, self.cfg.F_target)
        idx = list(range(self.cfg.memories))
        specs = [(self.r0, acs.eg_rule_action_request, {"mid": self.r0.map_to_middle_node["router_1"],
                                                         "path": path, "index": 0, "name": "router_0",
                                                         "reservation": res}),
                 (self.r1, acs.eg_rule_action_await, {"mid": self.r1.map_to_middle_node["router_0"],
                                                       "path": path, "index": 1})]
        for node, action, args in specs:
            rule = Rule(10, _drifting(action, self.link), acs.eg_rule_condition, args,
                        {"memory_indices": idx})
            rule.set_reservation(res)
            self.tl.schedule(Event(0, Process(node.resource_manager, "load", [rule])))

    # ------------------------------------------------------------- decisions
    def should_deliver(self, h, mem) -> bool:
        if self.mode == "target_oracle":
            q, _ = self.leader._true_state(mem)
            return q[0] >= self.cfg.F_target or len(h) >= 6
        return len(h) >= self.action.depth

    def next_frame(self, h):
        if self.mode == "target_oracle":
            return DEJMPS_FRAME if len(h) % 2 == 0 else 0
        return self.action.frames[len(h)]

    # ---------------------------------------------------------------- logging
    def _new_epoch(self):
        return {"raw": 0, "heralds": defaultdict(lambda: [0, 0]), "deliv": [], "tomo": defaultdict(lambda: [0, 0]),
                "abort": 0, "discard": 0, "wait": [], "wait_lvl": defaultdict(list),
                "storage": defaultdict(list)}

    def log_raw(self):
        self.ep["raw"] += 1

    def log_herald(self, frames, ok):
        c = self.ep["heralds"][tuple(frames)]
        c[0] += 1
        c[1] += int(ok)

    def log_delivery(self, F, level):
        self.ep["deliv"].append((F, level))

    def log_tomo(self, basis, err):
        c = self.ep["tomo"][basis]
        c[0] += 1
        c[1] += int(err)

    def log_abort(self):
        self.ep["abort"] += 1

    def log_storage(self, level, seconds):
        self.ep["storage"][level].append(seconds)

    def storage_profile(self, rmax=6, alpha=0.3):
        """EMA of storage time per level (operational timestamps)."""
        for k, v in self.ep["storage"].items():
            m = float(np.mean(v))
            self.storage_ema[k] = m if k not in self.storage_ema else (1 - alpha) * self.storage_ema[k] + alpha * m
        if not self.storage_ema:
            return None
        levels, last = [], None
        for r in range(rmax + 1):
            if r in self.storage_ema:
                last = self.storage_ema[r]
            elif last is not None:
                last = 2 * last                         # unseen deeper level: assume longer wait
            levels.append(last if last is not None else 0.0)
        return {"levels": levels, "final": self.storage_ema.get("final", 0.0)}

    def log_wait(self, seconds, level=0):
        self.ep["wait"].append(seconds)
        self.ep["wait_lvl"][level].append(seconds)

    # ------------------------------------------------------------ epoch clock
    def epoch_tick(self):
        ep, cfg = self.ep, self.cfg
        F = np.array([d[0] for d in ep["deliv"]]) if ep["deliv"] else np.zeros(0)
        good = int((F >= cfg.F_target).sum())
        self.records.append({
            "t": self.t, "raw": ep["raw"], "delivered": len(F), "good": good,
            "F_mean": float(F.mean()) if len(F) else np.nan,
            "heralds": int(sum(v[0] for v in ep["heralds"].values())),
            "tomo": int(sum(v[0] for v in ep["tomo"].values())), "abort": ep["abort"],
            "discard": ep["discard"], "withheld": ep.get("withheld", 0), "abstain": not self.deliver_ok,
            "depth": self.action.depth, "frames": list(self.action.frames),
            "mean_wait_s": float(np.mean(ep["wait"])) if ep["wait"] else np.nan,
            "wait_lvl": {int(k): float(np.mean(v)) for k, v in ep["wait_lvl"].items()},
            "storage": {str(k): float(np.mean(v)) for k, v in ep["storage"].items()},
            "herald_groups": {",".join(map(str, k)): v[:] for k, v in ep["heralds"].items()},
            "deliv_F": [float(d[0]) for d in ep["deliv"]],
            "est_err": (float(0.5 * np.abs(self.policy.estimate() - self.link.q_true[self.t]).sum())
                        if self.policy is not None and self.policy.estimate() is not None else np.nan),
        })
        if self.policy is not None:
            groups = [(frames, False, n, s) for frames, (n, s) in ep["heralds"].items()]
            tomo = {b: (n, k) for b, (n, k) in ep["tomo"].items()}
            prof = self.storage_profile()
            self.policy.observe({"action": self.action, "heralds": [], "herald_groups": groups,
                                 "probes": [], "tomo": tomo, "storage_s": prof})
        self.ep = self._new_epoch()
        self.t += 1
        if self.t >= self.T:
            return
        self.link.t = self.t
        if self.policy is not None:
            self.policy.q_true_now = self.link.q_true[self.t]
            plan = self.policy.plan(self.t)
            self.action, self.tomo_frac = plan.action, plan.tomo_frac
            self.deliver_ok = getattr(plan, "deliver", True)
        self.leader.sweep()
        self.tl.schedule(Event(int((self.t + 1) * cfg.epoch_s * PS), Process(self, "epoch_tick", [])))

    def run(self):
        self.tl.init()
        if self.policy is not None:
            self.policy.q_true_now = self.link.q_true[0]
            plan = self.policy.plan(0)
            self.action, self.tomo_frac = plan.action, plan.tomo_frac
            self.deliver_ok = getattr(plan, "deliver", True)
        self.tl.schedule(Event(int(self.cfg.epoch_s * PS), Process(self, "epoch_tick", [])))
        self.tl.stop_time = int((self.T + 0.5) * self.cfg.epoch_s * PS)
        self.tl.run()
        return self.records

    @staticmethod
    def summarize(records, skip=5):
        r = records[skip:]
        raw = sum(x["raw"] for x in r)
        good = sum(x["good"] for x in r)
        deliv = sum(x["delivered"] for x in r)
        span = len(r)
        return {"raw": raw, "good": good, "delivered": deliv,
                "goodput": good / max(raw, 1),
                "violation": (deliv - good) / max(deliv, 1),
                "good_per_epoch": good / max(span, 1),
                "mean_depth": float(np.mean([x["depth"] for x in r])) if r else np.nan,
                "abort": sum(x["abort"] for x in r),
                "withheld": sum(x.get("withheld", 0) for x in r),
                "abstain_epochs": float(np.mean([x.get("abstain", False) for x in r])) if r else 0.0,
                "discard": sum(x.get("discard", 0) for x in r),
                "est_err": float(np.nanmean([x["est_err"] for x in r])) if r else np.nan}
