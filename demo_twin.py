#!/usr/bin/env python3
"""Runs the Proposed Method with the digital twin executing the chosen actions, as in the benchmark of the paper.

    python3 demo_twin.py --pile aval_hom30 --seed 101
    python3 demo_twin.py --pile aval_het --seeds 100-131 --no-video
    python3 demo_twin.py --replay records/aval_hom30_101.json

The first command runs one scene and writes output/twin_<pile>_seed<seed>.mp4 with the record of the run, the second
runs several scenes without video and prints the rescue rate, the third writes the video of a stored run.
"""
import argparse
import json
import os
import shutil

ROOT = os.path.dirname(os.path.abspath(__file__))


def parse_seeds(text):
    seeds = []
    for part in str(text).split(","):
        if "-" in part:
            a, b = part.split("-")
            seeds.extend(range(int(a), int(b) + 1))
        elif part.strip():
            seeds.append(int(part))
    return seeds


def main():
    ap = argparse.ArgumentParser(description="rescue in the digital twin")
    ap.add_argument("--pile", default="aval_hom30", help="aval_hom30 (30 cubes), aval_hom50 (50 cubes), "
                    "aval_het (50 mixed pieces), aval_het80 (80 mixed pieces)")
    ap.add_argument("--seed", type=int, default=101)
    ap.add_argument("--seeds", default="", help="several scenes, for example 100-106")
    ap.add_argument("--replay", default="", help="stored run to be drawn instead of a new run")
    ap.add_argument("--model", default="models/cat/best.pt")
    ap.add_argument("--steps", type=int, default=0, help="action budget (default: 24 or 32 as in the paper)")
    ap.add_argument("--tau", type=float, default=0.90, help="rescue threshold on the exposure")
    ap.add_argument("--out", default="output")
    ap.add_argument("--no-video", action="store_true")
    ap.add_argument("--keep-frames", action="store_true")
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    a = ap.parse_args()

    from robot_demo import twin
    from robot_demo.overlay import encode
    from robot_demo.scenes import ACTION_BUDGET
    out = os.path.join(ROOT, a.out)
    os.makedirs(out, exist_ok=True)
    size = dict(width=a.width, height=a.height)

    if a.replay:
        record = json.load(open(a.replay))
        tag = f"{record['pile']}_seed{record['seed']}"
        frames = os.path.join(out, f"frames_twin_{tag}")
        n = twin.replay(record, frames, **size)
        video = os.path.join(out, f"twin_{tag}.mp4")
        encode(frames, video)
        print(f"{video}: {n} frames, {n / 30:.1f} s")
        if not a.keep_frames:
            shutil.rmtree(frames, ignore_errors=True)
        return

    seeds = parse_seeds(a.seeds) if a.seeds else [a.seed]
    rescued = 0
    for seed in seeds:
        tag = f"{a.pile}_seed{seed}"
        frames = None if (a.no_video or len(seeds) > 1) else os.path.join(out, f"frames_twin_{tag}")
        record = twin.run(a.pile, seed, os.path.join(ROOT, a.model), a.steps or ACTION_BUDGET[a.pile], tau=a.tau,
                          frames=frames, **(size if frames else {}))
        json.dump(record, open(os.path.join(out, f"run_twin_{tag}.json"), "w"), indent=1)
        rescued += int(record["rescue_success"])
        print(f"{a.pile} seed {seed}: exposure {record['initial_exposure']:.3f} -> {record['final_exposure']:.3f} in "
              f"{record['steps']} actions, {'rescued' if record['rescue_success'] else record['termination']}")
        if frames:
            video = os.path.join(out, f"twin_{tag}.mp4")
            encode(frames, video)
            print(f"{video}")
            if not a.keep_frames:
                shutil.rmtree(frames, ignore_errors=True)
    if len(seeds) > 1:
        print(f"{a.pile}: {rescued} of {len(seeds)} scenes rescued")


if __name__ == "__main__":
    main()
