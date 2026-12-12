#!/usr/bin/env python3
"""Runs the Proposed Method with the simulated UR5 arm executing the chosen actions.

    python3 demo.py --pile aval_het --seed 100
    python3 demo.py --pile aval_het --seed 100 --no-video

The first command writes output/arm_<pile>_seed<seed>.mp4 with the record of the run, the second only the record.
"""
import argparse
import json
import os
import shutil

ROOT = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser(description="rescue with the simulated arm")
    ap.add_argument("--pile", default="aval_het", help="aval_hom30 (30 cubes), aval_hom50 (50 cubes), "
                    "aval_het (50 mixed pieces), aval_het80 (80 mixed pieces)")
    ap.add_argument("--seed", type=int, default=100)
    ap.add_argument("--model", default="models/cat/best.pt")
    ap.add_argument("--steps", type=int, default=0, help="action budget (default: 24 or 32 as in the paper)")
    ap.add_argument("--tau", type=float, default=0.90, help="rescue threshold on the exposure")
    ap.add_argument("--out", default="output")
    ap.add_argument("--no-video", action="store_true")
    ap.add_argument("--keep-frames", action="store_true")
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    a = ap.parse_args()

    from robot_demo import arm
    from robot_demo.overlay import encode
    from robot_demo.scenes import ACTION_BUDGET
    out = os.path.join(ROOT, a.out)
    os.makedirs(out, exist_ok=True)
    tag = f"{a.pile}_seed{a.seed}"
    frames = None if a.no_video else os.path.join(out, f"frames_arm_{tag}")
    record, n = arm.run(a.pile, a.seed, os.path.join(ROOT, a.model), a.steps or ACTION_BUDGET[a.pile], tau=a.tau,
                        frames=frames, width=a.width, height=a.height)
    json.dump(record, open(os.path.join(out, f"run_arm_{tag}.json"), "w"), indent=1, default=str)
    print(f"{a.pile} seed {a.seed}: exposure {record['initial_exposure']:.3f} -> {record['final_exposure']:.3f} in "
          f"{record['steps']} actions ({record['failed']} failed), "
          f"{'rescued' if record['rescue_success'] else record['termination']}")
    if frames:
        video = os.path.join(out, f"arm_{tag}.mp4")
        encode(frames, video)
        print(f"{video}: {n} frames, {n / 30:.1f} s")
        if not a.keep_frames:
            shutil.rmtree(frames, ignore_errors=True)


if __name__ == "__main__":
    main()
