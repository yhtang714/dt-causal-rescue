"""Trains the ranker on the labelled interventions.

    python3 training/train.py --csv data/labelled_actions.csv --save_dir models/cat_new

A state is used if it has at least two candidates whose deliveries differ. The filtered table is written next to the
checkpoint and passed to trainer.py, which fits the candidate-set attention Transformer with the soft-rank loss.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from causal_core.access import ACCESS_FEATURE_NAMES
from causal_core.kinematic import KIN_FEATURE_NAMES

STATE_FEATURES = [
    "A_cube_x", "A_cube_y", "A_cube_z",
    "A_dx", "A_dy", "A_dz", "A_d", "A_d_xy",
    "A_exposure_proxy", "A_occluder_share", "A_indirect_occluder",
    "A_height_norm", "A_num_neighbors", "A_num_below", "A_num_above",
    "A_is_top", "A_support_depth", "A_is_graspable",
    "A_region_over_hammer", "A_region_xy_near",
]
GROUP_COLS = ["episode_id", "scene_id", "step_index"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--save_dir", default="models/cat_new")
    ap.add_argument("--target_col", default="cf_direct", help="label: the delivery measured in the twin")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--min-spread", type=float, default=1e-4,
                    help="states whose labels span less than this carry no ranking signal and are left out")
    a = ap.parse_args()
    feature_names = STATE_FEATURES + list(ACCESS_FEATURE_NAMES) + list(KIN_FEATURE_NAMES)

    df = pd.read_csv(a.csv)
    labelled = df[df[a.target_col].notna()].copy()
    sizes = labelled.groupby(GROUP_COLS).size()
    spread = labelled.groupby(GROUP_COLS)[a.target_col].agg(lambda v: float(v.max() - v.min()))
    keep = sizes[(sizes >= 2) & (spread >= a.min_spread)].index
    labelled = labelled.set_index(GROUP_COLS).loc[keep].reset_index()
    filtered = labelled[GROUP_COLS + ["candidate_id", "is_chosen"] + feature_names + [a.target_col]].copy()
    filtered["delta_E"] = filtered[a.target_col].astype(float)
    os.makedirs(a.save_dir, exist_ok=True)
    out_csv = os.path.join(a.save_dir, "train_filtered.csv")
    filtered.to_csv(out_csv, index=False)
    print(f"[train] {len(df)} actions -> {len(labelled)} actions in {len(keep)} states, {len(feature_names)} features")
    cmd = [sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), "trainer.py"),
           "--csv", out_csv, "--save_dir", a.save_dir, "--target_col", a.target_col, "--epochs", str(a.epochs),
           "--tie_break", "any", "--loss", "softrank", "--reg_temp", "0.1", "--causal_mode", "all"]
    print("[train]", " ".join(cmd), flush=True)
    sys.exit(subprocess.call(cmd))


if __name__ == "__main__":
    main()
