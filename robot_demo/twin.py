"""The rescue loop with the digital twin executing the chosen action, as in the benchmark, and its video."""
import os
import shutil
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2
import numpy as np
import pybullet as p

from causal_core.actions import BLADE_FOLLOWER, BLADE_PAD, PUSH_DIR_NAMES, action_str, apply_action, apply_push
from robot_demo import overlay as ov
from robot_demo.coordinator import RescueCoordinator
from robot_demo.scenes import PILE_NAMES, build_rescue_scene

SETTLE = 300
BLADE_RGBA = [0.15, 0.15, 0.17, 1.0]
STROKE, SETTLING = "push: stroke at half speed", "the pile settles"


def build(pile, seed, model=None):
    scene = build_rescue_scene(seed=seed, pile=pile)
    coord = RescueCoordinator(sim=scene.sim, model_path=model)
    coord.controller.ready()
    coord._target_id = int(scene.target_id)
    return scene.sim, coord, int(scene.target_id), [int(c) for c in scene.sim.get_ids()["cubes"]]


def measures(coord, target, cubes):
    state = coord._observe(target, cubes)
    return state, float(state["human_exposure"]), float(state.get("burial_depth_mean", 0.0))


def decide(coord, state, target, cubes):
    """Ranks the feasible actions and checks the top-ranked ones in the twin; returns the actions, the choice and the check."""
    feasible, _ = coord._feasible_set(state)
    feasible = sorted(int(c) for c in feasible)
    actions, access, _ = coord._build_action_set(state, feasible, target, cubes)
    if not actions:
        return feasible, actions, -1, {}
    decision = coord.policy_agent.select_actions(state, actions, access)
    scores = decision.all_scores or {}
    if len(actions) == 1:
        return feasible, actions, 0, dict(chosen=0, ranker_top=0, overrode_ranker=False, n_probes=0, exec_rank=0)
    index, info = coord.check_in_twin(decision, state, actions, target, cubes)
    info["rank_scores"] = {int(j): round(float(v), 4) for j, v in scores.items()}
    return feasible, actions, int(index), info


def execute(coord, sim, action, step, step_fn):
    """Applies the action with the simplified pick or stroke of the twin and lets the pile settle."""
    if action[0] == "push":
        moved = apply_push(sim, int(action[1]), int(action[2]), step_fn)
        step_fn(SETTLE)
        coord._push_history.setdefault(int(action[1]), []).append((step, int(action[2]), abs(float(moved))))
        coord._picks_since_push[int(action[1])] = 0
    else:
        apply_action(coord, sim, action, step_fn, k=step, settle=SETTLE)
        for k in list(coord._picks_since_push):
            coord._picks_since_push[k] = coord._picks_since_push.get(k, 0) + 1


class Video:
    """Frames of a twin run: a still for every decision, the stroke at half speed, the settling in real time."""

    def __init__(self, sim, coord, target, cubes, frames, scene, tau, width=1280, height=720, scale=1.5, dist=0.76):
        self.sim, self.coord, self.target, self.cubes = sim, coord, target, cubes
        self.frames, self.scene, self.tau = frames, scene, float(tau)
        self.width, self.height, self.scale = width - ov.SIDE, height, scale
        shutil.rmtree(frames, ignore_errors=True)
        os.makedirs(frames)
        self.view, self.proj = ov.twin_view(sim._toteA_pos[:2], dist, self.width, self.height)
        ov.set_alpha(ov.visual_colours([coord.controller.robot_id, sim._gripper_body_id, sim._mount_body_id]), 0.0)
        for i, c in enumerate(cubes):
            p.changeVisualShape(c, -1, rgbaColor=list(ov.NEUTRAL[i % len(ov.NEUTRAL)]) + [1.0])
        p.changeVisualShape(target, -1, rgbaColor=ov.TARGET_RGBA)
        self.bodies = set(p.getBodyUniqueId(i) for i in range(p.getNumBodies()))
        self.n, self.steps, self.tinted = 0, 0, None
        self.exposure, self.burial, self.burial0 = float("nan"), None, None
        self.text = dict(heading="", note="", rows=(), case="", action="")
        self.on_frame = self.status

    def write(self, view_bgr, phase="", hold=1):
        bgr = ov.with_sidebar(view_bgr, self.scene, phase=phase, exposure=self.exposure, burial=self.burial,
                              burial0=self.burial0, tau=self.tau, **self.text)
        for _ in range(hold):
            cv2.imwrite(os.path.join(self.frames, f"f{self.n:05d}.jpg"), bgr, [cv2.IMWRITE_JPEG_QUALITY, 95])
            self.n += 1

    def shot(self):
        return ov.render(self.view, self.proj, self.width, self.height, self.scale)

    def set_measures(self, exposure, burial):
        self.exposure, self.burial = exposure, burial
        if self.burial0 is None:
            self.burial0 = max(burial, 1e-6)

    def tint(self, piece):
        if self.tinted is not None:
            i = self.cubes.index(self.tinted)
            p.changeVisualShape(self.tinted, -1, rgbaColor=list(ov.NEUTRAL[i % len(ov.NEUTRAL)]) + [1.0])
        self.tinted = piece
        if piece is not None:
            p.changeVisualShape(piece, -1, rgbaColor=ov.PIECE_RGBA)

    def still(self, heading, note, hold):
        self.text = dict(heading=heading, note=note, rows=(), case="", action="")
        self.write(self.shot(), hold=hold)

    def decision(self, step, n_actions, info, action_text):
        rows = ov.decision_rows(info)
        note = (f"{n_actions} feasible actions, {len(rows)} checked" if rows
                else f"{n_actions} feasible action" + ("s" if n_actions != 1 else ""))
        self.text = dict(heading=f"Decision {step + 1}", note=note, rows=rows, case=ov.decision_case(info, rows), action="")
        self.tint(ov.parse_action(action_text)[1])
        self.write(ov.mark_candidates(self.shot(), self.view, self.proj, rows, self.target), hold=42 + 6 * len(rows))
        self.text["action"] = f"Action {step + 1}:  {ov.action_words(action_text)}"

    def blade(self):
        extra = [p.getBodyUniqueId(i) for i in range(p.getNumBodies()) if p.getBodyUniqueId(i) not in self.bodies]
        return extra[-1] if extra else None

    def status(self):
        blade = self.blade()
        if blade is not None:
            p.changeVisualShape(blade, -1, rgbaColor=BLADE_RGBA)
        self.write(self.shot(), phase=STROKE if blade is not None else SETTLING)

    def step_fn(self, n):
        for _ in range(int(n)):
            self.sim.step_simulation(1)
            self.steps += 1
            if self.steps % (4 if self.blade() is not None else 8) == 0:
                self.on_frame()

    def lift(self, piece, frames=14, rise=0.16):
        """A pick removes the piece at once in the twin; the frames show it leaving upwards."""
        pos, orn = p.getBasePositionAndOrientation(piece)
        for i in range(1, frames + 1):
            p.resetBasePositionAndOrientation(piece, [pos[0], pos[1], pos[2] + rise * (i / frames) ** 2], orn)
            self.write(self.shot(), phase="pick: the piece is removed")
        p.resetBasePositionAndOrientation(piece, pos, orn)

    def after(self, exposure, burial):
        self.set_measures(exposure, burial)
        self.tint(None)
        self.write(self.shot(), hold=15)

    def end(self, rescued, n_actions, exposure, burial):
        self.set_measures(exposure, burial)
        self.still("Target exposed" if rescued else "Target not exposed",
                   f"rescue complete after {n_actions} actions" if rescued else f"run ended after {n_actions} actions", 75)


def run(pile, seed, model, budget, tau=0.90, frames=None, log=print, **video_args):
    """Live run of the Proposed Method in the digital twin; returns the record of the run."""
    sim, coord, target, cubes = build(pile, seed, model)
    video = Video(sim, coord, target, cubes, frames, f"{PILE_NAMES[pile]}, scene {seed}", tau, **video_args) if frames else None
    step_fn = video.step_fn if video else (lambda n: sim.step_simulation(int(n)))
    state, e, burial = measures(coord, target, cubes)
    record = dict(pile=pile, seed=int(seed), tau=float(tau), budget=int(budget), initial_exposure=e,
                  initial_burial=burial, log=[])
    if video:
        video.set_measures(e, burial)
        video.still("Target buried", "under the pile", 45)
    termination, step = "max_steps", 0
    while step < budget:
        state, e, burial = measures(coord, target, cubes)
        if e >= tau:
            termination = "success"
            break
        t0 = time.process_time()
        feasible, actions, index, info = decide(coord, state, target, cubes)
        cpu = time.process_time() - t0
        if not actions:
            termination = "no_feasible"
            break
        action = actions[index]
        if video:
            video.set_measures(e, burial)
            video.decision(step, len(actions), info, action_str(action))
            if action[0] == "pick":
                video.lift(int(action[1]))
        execute(coord, sim, action, step, step_fn)
        _, e2, burial2 = measures(coord, target, cubes)
        if video:
            video.after(e2, burial2)
        entry = dict(step=step, exposure=e, exposure_after=e2, burial=burial, burial_after=burial2,
                     n_picks=len(feasible), n_actions=len(actions), action=action_str(action),
                     is_push=int(action[0] == "push"), decision_cpu_s=round(cpu, 3))
        entry.update(info)
        record["log"].append(entry)
        log(f"{pile} {seed} action {step + 1:2d}: E {e:.3f} -> {e2:.3f}  L {burial:.2f} -> {burial2:.2f}  "
            f"{action_str(action):>14s}  [{len(actions)} feasible, {info.get('n_probes', 0)} checked, {cpu:.1f} s]")
        step += 1
    _, e, burial = measures(coord, target, cubes)
    if termination == "max_steps" and e >= tau:
        termination = "success"
    record.update(final_exposure=e, final_burial=burial, steps=step, termination=termination,
                  rescue_success=bool(termination == "success"),
                  n_pushes=sum(x["is_push"] for x in record["log"]), n_picks=sum(1 - x["is_push"] for x in record["log"]))
    if video:
        video.end(record["rescue_success"], step, e, burial)
    p.disconnect()
    return record


def _set_state(coord, state, target):
    placed = set()
    for b, q in state.items():
        p.resetBasePositionAndOrientation(int(b), q[:3], q[3:])
        p.resetBaseVelocity(int(b), [0, 0, 0], [0, 0, 0])
        if int(b) != target and q[0] > 4.0:
            placed.add(int(b))
    coord._placed = placed


def _parse(text):
    kind, piece, direction = ov.parse_action(text)
    return ("pick", piece) if kind == "pick" else ("push", piece, PUSH_DIR_NAMES.index(direction))


def replay(record, frames, log=print, **video_args):
    """Video of a stored run. Every decision and every state between two actions are the stored ones; the motion of an
    action is simulated again from the stored state and ends in the next stored state."""
    pile, seed, tau = record["pile"], int(record["seed"]), float(record["tau"])
    sim, coord, target, cubes = build(pile, seed)
    video = Video(sim, coord, target, cubes, frames, f"{PILE_NAMES[pile]}, scene {seed}", tau, **video_args)
    shape = p.createVisualShapeArray(shapeTypes=[p.GEOM_BOX, p.GEOM_BOX],
                                     halfExtents=[list(BLADE_PAD["half"]), list(BLADE_FOLLOWER["half"])],
                                     visualFramePositions=[[0, 0, BLADE_PAD["dz"]], [0, 0, BLADE_FOLLOWER["dz"]]],
                                     rgbaColors=[BLADE_RGBA, BLADE_RGBA])
    ghost = p.createMultiBody(baseMass=0, baseVisualShapeIndex=shape, basePosition=[0, 0, -5.0])
    video.bodies.add(ghost)
    states = record["states"]
    _set_state(coord, states[0], target)
    _, e, burial = measures(coord, target, cubes)
    video.set_measures(e, burial)
    video.still("Target buried", "under the pile", 45)
    for k, entry in enumerate(record["log"]):
        _set_state(coord, states[k], target)
        _, e, burial = measures(coord, target, cubes)
        if abs(e - entry["exposure"]) > 1e-9 or abs(burial - entry["burial"]) > 1e-9:
            raise RuntimeError(f"state {k} does not reproduce the stored exposure and burial depth")
        action = _parse(entry["action"])
        video.set_measures(e, burial)
        video.decision(k, entry["n_actions"], entry, entry["action"])
        if action[0] == "pick":
            video.lift(action[1])
        alive = [c for c in cubes if c not in coord._placed and c != (action[1] if action[0] == "pick" else -1)]
        track = []

        def keep():
            blade = video.blade()
            track.append(({b: p.getBasePositionAndOrientation(b) for b in alive + [target]},
                          p.getBasePositionAndOrientation(blade) if blade is not None else None))
        video.on_frame = keep
        execute(coord, sim, action, k, video.step_fn)
        end, nxt = track[-1][0], states[k + 1]
        shift = {}
        for b, (pos, orn) in end.items():
            q = nxt[str(b)]
            turn = p.multiplyTransforms([0, 0, 0], q[3:], [0, 0, 0], p.invertTransform([0, 0, 0], orn)[1])[1]
            if turn[3] < 0:
                turn = [-v for v in turn]
            shift[b] = (np.array(q[:3]) - np.array(pos), turn)
        worst = max(float(np.linalg.norm(s[0])) for s in shift.values())
        for i, (poses, blade) in enumerate(track):
            w = (i + 1) / len(track)
            w = w * w * (3 - 2 * w)
            for b, (pos, orn) in poses.items():
                dpos, turn = shift[b]
                part = p.getQuaternionSlerp([0, 0, 0, 1], turn, w)
                p.resetBasePositionAndOrientation(b, (np.array(pos) + w * dpos).tolist(),
                                                  p.multiplyTransforms([0, 0, 0], part, [0, 0, 0], orn)[1])
            if blade is not None:
                p.resetBasePositionAndOrientation(ghost, blade[0], blade[1])
            else:
                p.resetBasePositionAndOrientation(ghost, [0, 0, -5.0], [0, 0, 0, 1])
            video.write(video.shot(), phase=STROKE if blade is not None else SETTLING)
        p.resetBasePositionAndOrientation(ghost, [0, 0, -5.0], [0, 0, 0, 1])
        _set_state(coord, nxt, target)
        video.after(entry["exposure_after"], entry["burial_after"])
        log(f"{pile} {seed} action {k + 1:2d}: E {entry['exposure']:.3f} -> {entry['exposure_after']:.3f}  "
            f"{entry['action']:>14s}  [{len(track)} frames, largest alignment {1000 * worst:.1f} mm]")
    video.end(bool(record["rescue_success"]), len(record["log"]), record["final_exposure"], record["final_burial"])
    p.disconnect()
    return video.n
