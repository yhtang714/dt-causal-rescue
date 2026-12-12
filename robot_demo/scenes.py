"""Scene presets and the scene builder."""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import List, Optional

import pybullet as p

from sim import PyBulletSim


@dataclass
class Scene:
    sim: PyBulletSim
    target_id: Optional[int]
    cube_ids: List[int]


PILE_PRESETS = {
    "aval_hom30": dict(heterogeneous=False, aval_count=30, aval_batch=5,
                       aval_radius=0.075, aval_bury_batches=5, aval_height=0.26, aval_tilt_deg=35.0),
    "aval_hom50": dict(heterogeneous=False, aval_count=50, aval_batch=5,
                       aval_radius=0.075, aval_bury_batches=5, aval_height=0.26, aval_tilt_deg=35.0),
    "aval_het": dict(heterogeneous=True, aval_count=50, aval_batch=5,
                     aval_radius=0.075, aval_bury_batches=5, aval_height=0.26, aval_tilt_deg=35.0),
    "aval_het80": dict(heterogeneous=True, aval_count=80, aval_batch=3,
                       aval_radius=0.085, aval_bury_batches=27, aval_height=0.10, aval_tilt_deg=35.0),
}
PILE_NAMES = {"aval_hom30": "30 cubes", "aval_hom50": "50 cubes", "aval_het": "50 mixed pieces",
              "aval_het80": "80 mixed pieces"}
ACTION_BUDGET = {"aval_hom30": 24, "aval_hom50": 32, "aval_het": 24, "aval_het80": 32}
SCENE_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scenes")


def build_rescue_scene(seed: int = 42, gui: bool = False, pile: str = "aval_het") -> Scene:
    if pile not in PILE_PRESETS:
        raise ValueError(f"unknown pile preset {pile!r}; choose from {sorted(PILE_PRESETS)}")
    params = dict(PILE_PRESETS[pile])
    cache_dir = os.environ.get("PILE_CACHE", SCENE_DIR)
    cache_path = os.path.join(cache_dir, f"{pile}_{seed}.json")
    if os.path.exists(cache_path):
        params["restore_poses"] = cache_path
    try:
        sim = PyBulletSim(gui=gui, seed=seed, **params)
    except RuntimeError as e:
        if "scene cache" not in str(e) or "restore_poses" not in params:
            raise
        print(f"[scenes] {e} -- rebuilding in full", flush=True)
        try:
            p.disconnect()
        except Exception:
            pass
        params.pop("restore_poses", None)
        os.remove(cache_path)
        sim = PyBulletSim(gui=gui, seed=seed, **params)
    if os.environ.get("PILE_CACHE") and not os.path.exists(cache_path):
        sim.save_poses(cache_path)
    ids = sim.get_ids()
    target_id = int(ids["target"])
    cube_ids = [int(c) for c in ids.get("cubes", [])]
    return Scene(sim=sim, target_id=target_id, cube_ids=cube_ids)
