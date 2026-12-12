"""Merges the label files of the four groups into one training table.

    python3 training/merge.py data/het50.csv data/hom50.csv data/het80.csv data/hom30.csv --out data/all.csv

The scene and episode numbers of the i-th file are shifted by 1000 i, so that they stay unique. The trap flag is set
with the thresholds of the check in the digital twin.
"""
import argparse
import os

import pandas as pd

TRAP_DE = -0.02
TRAP_DL = -0.10


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", nargs="+")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    parts = []
    for i, path in enumerate(a.csv):
        d = pd.read_csv(path)
        d["pile"] = os.path.splitext(os.path.basename(path))[0]
        d["scene_id"] = d["scene_id"].astype(int) + 1000 * i
        d["episode_id"] = d["episode_id"].astype(int) + 1000 * i
        parts.append(d)
    df = pd.concat(parts, ignore_index=True)
    df["cf_occ"] = df["cf_occ_share_removed"].where(df["action_type"] == "pick", 0.0)
    df["cf_trap_strict"] = df["cf_trap"]
    df["cf_trap"] = ((df["cf_delta_E"] < TRAP_DE) | (df["cf_delta_layers"] < TRAP_DL) | (df["cf_deadend"] < 0)).astype(int)
    df["cf_pen"] = df["cf_direct"] - 0.10 * df["cf_trap"]
    df.to_csv(a.out, index=False)
    print(f"{len(df)} actions, {df.groupby(['scene_id', 'step_index']).ngroups} states, "
          f"{df['scene_id'].nunique()} scenes -> {a.out}")


if __name__ == "__main__":
    main()
