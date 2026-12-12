"""The rescue loop with the UR5 arm executing the chosen actions, and its video."""
import os
import shutil
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2
import numpy as np
import pybullet as p

from robot_demo import overlay as ov
from robot_demo.coordinator import RescueCoordinator
from robot_demo.scenes import PILE_NAMES, build_rescue_scene

CONTACT = {"DESCEND", "DESCEND(compliant)", "STROKE", "CLOSE", "PRESHAPE", "LIFT", "RISE"}
APPROACH = {"PREGRASP_SAFE", "APPROACH", "OPEN"}
PUSH_WORDS = {"DESCEND": "push: lowering the closed jaws", "DESCEND(compliant)": "push: compliant descent",
              "STROKE": "push: stroke", "RISE": "push: rising"}
PICK_WORDS = {"PREGRASP_SAFE": "approach", "APPROACH": "approach", "DESCEND": "pick: descending",
              "PRESHAPE": "pick: opening the jaws", "CLOSE": "pick: closing", "LIFT": "pick: lifting",
              "TRANSIT(planned)": "transit", "ROTATE_TO_PLACE": "transit", "ROTATE_TO_PICK": "transit",
              "LOWER": "placing", "OPEN": "releasing", "RETREAT": "retreat", "HOME": "parking", "READY": "ready",
              "INIT": ""}


def run(pile, seed, model, budget, tau=0.90, frames=None, log=print, width=1280, height=720, scale=1.25):
    """Live run of the Proposed Method with the arm; returns the record of the run. Controller time-outs follow the
    simulated time, so that a run with frames and a run without frames take the same decisions."""
    wall_clock = time.time
    clock = {"t": wall_clock()}
    time.time = lambda: clock["t"]
    scene = build_rescue_scene(seed=seed, pile=pile)
    sim, target = scene.sim, int(scene.target_id)
    coord = RescueCoordinator(sim=sim, model_path=model, max_steps=int(budget), stop_thresh=float(tau))
    c = coord.controller
    cubes = [int(x) for x in sim.get_ids()["cubes"]]
    render = frames is not None
    if render:
        shutil.rmtree(frames, ignore_errors=True)
        os.makedirs(frames)
    title = f"{PILE_NAMES[pile]}, scene {seed}"
    phase = {"name": "INIT"}
    push = {"on": False, "piece": None}
    tint = {"held": None, "pushed": None, "colour": None}
    n = {"frame": 0, "step": 0, "action": 0}
    text = {"action": ""}
    measure = {"E": float("nan"), "L": None, "L0": None}
    cam = {"mode": "wide", "hold": 0}
    proj_wide = p.computeProjectionMatrixFOV(60, width / height, 0.01, 3.0)
    proj_close = p.computeProjectionMatrixFOV(50, width / height, 0.01, 3.0)
    tote = np.array(sim._toteA_pos[:2], dtype=float)
    lo, hi = c._tray_interior_bounds(int(sim.get_ids()["toteA"]))
    tote_half, tote_top = 0.5 * (np.array(hi[:2]) - np.array(lo[:2])), float(hi[2])
    hidden = ov.visual_colours([c.robot_id, sim._gripper_body_id, sim._mount_body_id]) if render else []

    def write(bgr, hold=1):
        for _ in range(hold):
            cv2.imwrite(os.path.join(frames, f"f{n['frame']:05d}.jpg"), bgr, [cv2.IMWRITE_JPEG_QUALITY, 95])
            n["frame"] += 1

    def twin_shot(w, h, centre, dist):
        """View from above without the arm, as the digital twin sees the pile."""
        view, proj = ov.twin_view(centre, dist, w, h)
        ov.set_alpha(hidden, 0.0)
        try:
            return ov.render(view, proj, w, h, 1.5), view, proj
        finally:
            ov.set_alpha(hidden, 1.0)

    def observe():
        state = coord._observe(target, cubes)
        measure["E"], measure["L"] = float(state["human_exposure"]), float(state.get("burial_depth_mean", 0.0))
        if measure["L0"] is None:
            measure["L0"] = max(measure["L"], 1e-6)

    def still(heading, note, hold):
        if render:
            bgr, _, _ = twin_shot(width - ov.SIDE, height, tote, 0.76)
            write(ov.with_sidebar(bgr, title, heading, note, exposure=measure["E"], burial=measure["L"],
                                  burial0=measure["L0"], tau=tau), hold)

    def on_decision(step, state, actions, chosen, info):
        measure["E"], measure["L"] = float(state["human_exposure"]), float(state.get("burial_depth_mean", 0.0))
        n["action"], text["action"] = step + 1, ov.action_words(actions[chosen])
        if not render:
            return
        rows = ov.decision_rows(dict(info or {}, chosen=chosen))
        note = (f"{len(actions)} feasible actions, {len(rows)} checked" if rows
                else f"{len(actions)} feasible action" + ("s" if len(actions) != 1 else ""))
        bgr, view, proj = twin_shot(width - ov.SIDE, height, tote, 0.76)
        bgr = ov.mark_candidates(bgr, view, proj, rows, target)
        write(ov.with_sidebar(bgr, title, f"Decision {step + 1}", note, rows, ov.decision_case(info or {}, rows),
                              f"Action {step + 1}:  {text['action']}", "executed by the arm",
                              measure["E"], measure["L"], measure["L0"], tau), 42 + 6 * len(rows))
    coord.on_decision = on_decision

    def held():
        cid = c._grasp_constraint_id
        if cid is None:
            return None
        try:
            return int(p.getConstraintInfo(cid)[2])
        except Exception:
            return None

    def every():
        name = phase["name"]
        if push["on"]:
            if name in ("DESCEND", "DESCEND(compliant)", "STROKE", "RISE"):
                return 8
            if name == "PRESHAPE":
                return 16
            if name == "OPEN":
                return 32
        return 8 if name in CONTACT else (16 if name in APPROACH else 32)

    def capture(interval):
        piece = held()
        if piece is not None and tint["held"] != piece:
            p.changeVisualShape(piece, -1, rgbaColor=ov.PIECE_RGBA)
            tint["held"] = piece
        if push["on"] and tint["pushed"] != push["piece"]:
            shapes = p.getVisualShapeData(push["piece"])
            tint["pushed"], tint["colour"] = push["piece"], (list(shapes[0][7]) if shapes else None)
            p.changeVisualShape(push["piece"], -1, rgbaColor=ov.PIECE_RGBA)
        wrist = np.array(p.getLinkState(c.robot_id, c.end_effector_index)[0])
        tip = np.array(c._get_tip_pos())
        inside = (abs(tip[0] - tote[0]) < tote_half[0] + 0.06 and abs(tip[1] - tote[1]) < tote_half[1] + 0.06
                  and tip[2] < tote_top + 0.14)
        want = "close" if inside else "wide"
        if want != cam["mode"]:
            cam["hold"] += 1
            if cam["hold"] >= 3:
                cam["mode"], cam["hold"] = want, 0
        else:
            cam["hold"] = 0
        if cam["mode"] == "close":
            look = tip + np.array([0.0, 0.0, -0.04])
            azimuth = np.arctan2(look[1], look[0]) + np.deg2rad(80)
            pitch, dist, proj = np.deg2rad(-58), 0.40, proj_close
        else:
            obj = np.array(p.getBasePositionAndOrientation(piece)[0]) if piece is not None else None
            look = 0.5 * (wrist + obj) if obj is not None else wrist + np.array([0.0, 0.0, -0.12])
            azimuth = np.arctan2(look[1], look[0]) + np.deg2rad(35)
            pitch, dist, proj = np.deg2rad(-22), 0.9, proj_wide
        eye = look + dist * np.array([np.cos(pitch) * np.cos(azimuth), np.cos(pitch) * np.sin(azimuth), -np.sin(pitch)])
        bgr = ov.render(p.computeViewMatrix(eye.tolist(), look.tolist(), [0, 0, 1]), proj, width, height, scale, shadow=0)
        if cam["mode"] == "close":
            w, h = width // 4, int(width // 4 * 1.25)
            small, _, _ = twin_shot(w, h, tote, 0.62)
            cv2.rectangle(small, (0, 0), (w - 1, h - 1), (255, 255, 255), 2)
            bgr[16:16 + h, width - w - 16:width - 16] = small
        words = PUSH_WORDS.get(phase["name"], "push") if push["on"] else PICK_WORDS.get(phase["name"], phase["name"].lower())
        speed = {8: "1x", 16: "2x", 32: "4x"}[int(interval)]
        write(ov.draw_status(bgr, f"Action {n['action']}" if n["action"] else "", text["action"],
                             f"{words}   {speed}" if words else speed, measure["E"], measure["L"], measure["L0"], tau))

    step_once = sim.step_simulation

    def step_simulation(count):
        for _ in range(int(count)):
            step_once(1)
            clock["t"] += 1.0 / 240.0
            n["step"] += 1
            if render and n["step"] % every() == 0:
                capture(every())
    sim.step_simulation = step_simulation

    def tag(name, fn):
        def wrapped(*args, **kwargs):
            old, phase["name"] = phase["name"], name
            try:
                return fn(*args, **kwargs)
            finally:
                phase["name"] = old
        return wrapped

    def push_request(req, *args, **kwargs):
        push.update(on=True, piece=int(req.target_id))
        try:
            return execute_push(req, *args, **kwargs)
        finally:
            push.update(on=False, piece=None)
            if tint["pushed"] is not None and tint["colour"] is not None:
                p.changeVisualShape(tint["pushed"], -1, rgbaColor=tint["colour"])
            tint["pushed"] = None
    execute_push, c.execute_push_request = c.execute_push_request, push_request

    def move_tip(tip, *args, **kwargs):
        old = phase["name"]
        if push["on"]:
            cur, goal = np.array(c._get_tip_pos()), np.array(tip, dtype=float)
            if abs(goal[2] - cur[2]) < 0.02 and np.linalg.norm(goal[:2] - cur[:2]) > 0.003:
                phase["name"] = "STROKE"
            elif goal[2] > cur[2] + 0.02:
                phase["name"] = "RISE"
            else:
                phase["name"] = "DESCEND"
        else:
            phase["name"] = "LIFT" if held() is not None else ("DESCEND" if tip[2] < 0.2 else "APPROACH")
        try:
            return plain_move_tip(tip, *args, **kwargs)
        finally:
            phase["name"] = old
    plain_move_tip, c._move_tip = c._move_tip, move_tip

    def servo_tip(tip, *args, **kwargs):
        old = phase["name"]
        phase["name"] = "DESCEND(compliant)" if push["on"] else old
        try:
            return plain_servo_tip(tip, *args, **kwargs)
        finally:
            phase["name"] = old
    plain_servo_tip, c._servo_tip_monitored = c._servo_tip_monitored, servo_tip

    def move_tip_validated(tip, *args, **kwargs):
        old = phase["name"]
        if kwargs.get("use_planning"):
            phase["name"] = "TRANSIT(planned)"
        elif held() is not None:
            phase["name"] = "LOWER"
        elif not old.startswith("PREGRASP"):
            phase["name"] = "RETREAT"
        try:
            return plain_move_tip_validated(tip, *args, **kwargs)
        finally:
            phase["name"] = old
    plain_move_tip_validated, c._move_tip_validated = c._move_tip_validated, move_tip_validated

    c.rotate_to_place_side = tag("ROTATE_TO_PLACE", c.rotate_to_place_side)
    c.rotate_to_pick_side = tag("ROTATE_TO_PICK", c.rotate_to_pick_side)
    c.home = tag("HOME", c.home)
    c.ready = tag("READY", c.ready)
    c._move_safe = tag("PREGRASP_SAFE", c._move_safe)
    sim.close_gripper = tag("CLOSE", sim.close_gripper)
    sim.open_gripper = tag("OPEN", sim.open_gripper)
    sim.set_gripper_opening = tag("PRESHAPE", sim.set_gripper_opening)

    observe()
    still("Target buried", "under the pile", 45)
    result = coord.run(target_id=target, seed=seed)
    observe()
    rescued = bool(result.rescue_success)
    still("Target exposed" if rescued else "Target not exposed",
          f"rescue complete after {result.steps_completed} actions" if rescued
          else f"run ended after {result.steps_completed} actions", 75)
    record = dict(pile=pile, seed=int(seed), tau=float(tau), budget=int(budget),
                  initial_exposure=result.initial_exposure, final_exposure=result.final_exposure,
                  steps=result.steps_completed, succeeded=result.successful_placements, failed=result.failed_attempts,
                  termination=result.termination_reason, rescue_success=rescued, step_log=result.step_log)
    for s in result.step_log:
        if s["state"] == "EXECUTE":
            action, ok = s["action"], s["status"].endswith("SUCCESS")
        if s["state"] == "VERIFY":
            log(f"{pile} {seed} action {s['step'] + 1:2d}: E {s['exposure_before']:.3f} -> "
                f"{s['exposure_immediately_after']:.3f}  {action:>14s}  {'ok' if ok else 'failed'}")
    p.disconnect()
    time.time = wall_clock
    return record, n["frame"]
