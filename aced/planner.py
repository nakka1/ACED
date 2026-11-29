"""Action space and vectorised utility evaluation.

An *action* is a recurrence protocol: a tuple of frames (one per round) plus a
``twirl`` flag (BBPSSW-style Werner twirl before every round).  The empty tuple
means "deliver raw pairs".

The planner evaluates, for a batch of candidate states (posterior particles),
the delivered fidelity and the expected yield of every action in an action set,
using a tree so that shared prefixes are computed once.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import product

import numpy as np

from .bell import CANON_FRAMES, DEJMPS_FRAME, N_FRAMES, LocalNoise, deliver, distill_round


@dataclass(frozen=True)
class Action:
    frames: tuple = ()
    twirl: bool = False

    @property
    def depth(self) -> int:
        return len(self.frames)


ALL_FRAMES = tuple(range(N_FRAMES))


def full_actions(rmax: int, frames: tuple = ALL_FRAMES) -> list[Action]:
    acts = [Action(())]
    for r in range(1, rmax + 1):
        acts += [Action(tuple(fr)) for fr in product(frames, repeat=r)]
    return acts


def dejmps_actions(rmax: int) -> list[Action]:
    seq = [DEJMPS_FRAME if i % 2 == 0 else 0 for i in range(rmax)]
    return [Action(tuple(seq[:r])) for r in range(rmax + 1)]


def bbpssw_actions(rmax: int) -> list[Action]:
    return [Action((0,) * r, twirl=True) for r in range(rmax + 1)]


ACTION_SPACES = {"full": full_actions, "dejmps": dejmps_actions, "bbpssw": bbpssw_actions}


def evaluate_actions(q: np.ndarray, actions: list[Action], noise: LocalNoise):
    """Fidelity and yield of each action for each state.

    q : (K, 4).  Returns F (K, A), Y (K, A).
    Uses memoisation on prefixes so a tree of shared prefixes costs one round per node.
    """
    K = q.shape[0]
    cache: dict = {((), False): (q, np.ones(K))}

    def get(frames, twirl):
        key = (frames, twirl)
        if key in cache:
            return cache[key]
        prev_q, prev_y = get(frames[:-1], twirl)
        qo, p = distill_round(prev_q, frames[-1], noise, twirl, level=len(frames) - 1)
        val = (qo, prev_y * p / 2.0)
        cache[key] = val
        return val

    F = np.empty((K, len(actions)))
    Y = np.empty((K, len(actions)))
    for j, a in enumerate(actions):
        qo, y = get(a.frames, a.twirl)
        F[:, j] = deliver(qo, noise)[:, 0]
        Y[:, j] = y
    return F, Y


def evaluate_actions_fast_full(q: np.ndarray, rmax: int, noise: LocalNoise,
                               frames: tuple = ALL_FRAMES):
    """Level-wise vectorised evaluation of the full frame tree (same ordering as
    ``full_actions(rmax, frames)``)."""
    K = q.shape[0]
    Fs, Ys = [deliver(q, noise)[:, :1]], [np.ones((K, 1))]
    level_q = q[:, None, :]                      # (K, 1, 4)
    level_y = np.ones((K, 1))
    for r in range(rmax):
        outs, ps = [], []
        for f in frames:
            qo, p = distill_round(level_q, f, noise, level=r)
            outs.append(qo)
            ps.append(p)
        qn = np.stack(outs, axis=2)              # (K, M, nf, 4)
        pn = np.stack(ps, axis=2)                # (K, M, nf)
        level_q = qn.reshape(K, -1, 4)
        level_y = (level_y[:, :, None] * pn / 2.0).reshape(K, -1)
        Fs.append(deliver(level_q, noise)[:, :, 0])
        Ys.append(level_y)
    return np.concatenate(Fs, axis=1), np.concatenate(Ys, axis=1)


def goodput_table(F: np.ndarray, Y: np.ndarray, F_target: float) -> np.ndarray:
    return Y * (F >= F_target)
