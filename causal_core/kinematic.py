"""Kinematic-lookahead features of an action: the exposure and burial change the action would produce if the
piece moved and nothing else did (piece teleported away for a pick, translated by the stroke length for a push),
measured by recasting the view rays.  No dynamics is simulated, so the cost is one state analysis per action."""
from __future__ import annotations

from typing import Dict, List, Sequence


import pybullet as p

from causal_core.actions import apply_push_kinematic

KIN_FEATURE_NAMES: List[str] = ["K_dE", "K_dL", "K_done"]


def kinematic_effect(coord, state, a, k, target, all_cubes) -> Dict[str, float]:
    e0 = float(state["human_exposure"])
    l0 = float(state.get("burial_depth_mean", 0.0))
    sid = p.saveState()
    placed_backup = set(coord._placed)
    try:
        if a[0] == "pick":
            cid = int(a[1])
            pos, orn = p.getBasePositionAndOrientation(cid)
            p.resetBasePositionAndOrientation(cid, [5.0, 5.0, 0.5 + 0.1 * (k % 40)], orn)
            coord._placed.add(cid)
        else:
            apply_push_kinematic(coord.sim, int(a[1]), int(a[2]), lambda n: None)
        st = coord._observe(target, all_cubes)
        e1 = float(st["human_exposure"])
        l1 = float(st.get("burial_depth_mean", 0.0))
    finally:
        p.restoreState(sid)
        p.removeState(sid)
        coord._placed = placed_backup
    return dict(K_dE=float(e1 - e0), K_dL=float(l0 - l1), K_done=float(e1 >= coord.exposed_thresh > e0))


def add_kinematic_features(coord, state, actions: Sequence[tuple], access: Dict[int, Dict[str, float]],
                           target: int, all_cubes: Sequence[int]) -> Dict[int, Dict[str, float]]:
    out = {}
    for i, a in enumerate(actions):
        d = dict(access.get(i, {}))
        d.update(kinematic_effect(coord, state, a, i, target, all_cubes))
        out[i] = d
    return out
