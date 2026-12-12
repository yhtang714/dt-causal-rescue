"""PyBullet scene: UR5 with a Robotiq 2F-85, two totes, the target and the collapsed pile of pieces."""
import pybullet as p
import pybullet_data
import numpy as np
import math
import json
import os
from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class MotionResult:
    reached: bool
    elapsed: float
    max_joint_error: float
    final_joints: List[float] = field(default_factory=list)
    timed_out: bool = False


class PyBulletSim:

    DEFAULT_MAX_JOINT_VELOCITY = 3.0

    def __init__(self, gui=False, seed=13, heterogeneous=False, aval_count=90, aval_batch=6, aval_radius=0.075,
                 aval_bury_batches=5, aval_height=0.26, aval_tilt_deg=35.0, restore_poses=None,
                 settle_steps=3000, low_friction=0.5):
        self._rng = np.random.default_rng(seed)
        self._sim_steps = 0
        self._heterogeneous = heterogeneous
        self._aval_count = int(aval_count)
        self._aval_batch = int(aval_batch)
        self._aval_radius = float(aval_radius)
        self._aval_bury_batches = int(aval_bury_batches)
        self._aval_height = float(aval_height)
        self._aval_tilt_deg = float(aval_tilt_deg)
        self._restore_poses = restore_poses
        # one draw is kept from an earlier layout option, so that a seed gives the pile it gave for the paper
        self._rng.choice(["x-", "x+", "y-", "y+"])

        assets = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets")
        target_urdf = os.path.join(assets, "objects", "dumbbell.urdf")
        tote_urdf = os.path.join(assets, "tote", "toteA_tall.urdf")
        self._cube_urdf = os.path.join(assets, "objects", "cube.urdf")

        self._workspace1_bounds = np.array([
            [-0.6, -0.1],
            [-0.25, 0.25],
            [0.0, 0.6],
        ])
        self._workspace2_bounds = np.copy(self._workspace1_bounds)
        self._workspace2_bounds[0, :] = - self._workspace2_bounds[0, ::-1]

        p.connect(p.GUI if gui else p.DIRECT)

        p.setAdditionalSearchPath(pybullet_data.getDataPath())
        self._plane_id = p.loadURDF("plane.urdf")
        p.setGravity(0, 0, -9.8)
        p.setTimeStep(1.0 / 240.0)
        p.setPhysicsEngineParameter(numSolverIterations=150)
        p.setPhysicsEngineParameter(deterministicOverlappingPairs=1)

        assets_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets")
        ur5_urdf = os.path.join(assets_dir, "ur5", "ur5.urdf")
        mount_urdf = os.path.join(assets_dir, "ur5", "mount.urdf")

        self.robot_body_id = p.loadURDF(
            ur5_urdf,
            [0, 0, 0.4], p.getQuaternionFromEuler([0, 0, 0])
        )
        self._mount_body_id = p.loadURDF(
            mount_urdf,
            [0, 0, 0.2], p.getQuaternionFromEuler([0, 0, 0])
        )

        self._gripper_body_id = None
        self.robot_end_effector_link_index = 9
        self._robot_tool_offset = [0, 0, -0.05]
        self._tool_tip_to_ee_joint = np.array([0, 0, 0.15])

        robot_joint_info = [p.getJointInfo(self.robot_body_id, i)
                            for i in range(p.getNumJoints(self.robot_body_id))]
        self._robot_joint_indices = [x[0] for x in robot_joint_info if x[2] == p.JOINT_REVOLUTE]
        self._joint_epsilon = 1e-3

        self.robot_home_joint_config = [-np.pi, -np.pi/2, np.pi/2, -np.pi/2, -np.pi/2, 0]
        self.robot_goal_joint_config = [0, -np.pi/2, np.pi/2, -np.pi/2, -np.pi/2, 0]
        self.move_joints(self.robot_home_joint_config, speed=1.0)

        self.load_gripper()
        self.open_gripper()

        self._toteA_pos = (self._workspace1_bounds[:, 0] + self._workspace1_bounds[:, 1]) / 2.0
        self._toteA_pos[2] = 0.01
        self._toteA_id = p.loadURDF(
            tote_urdf, self._toteA_pos, p.getQuaternionFromEuler([0, 0, 0]), useFixedBase=True
        )

        self._toteB_pos = (self._workspace2_bounds[:, 0] + self._workspace2_bounds[:, 1]) / 2.0
        self._toteB_pos[2] = 0.01
        self._toteB_id = p.loadURDF(
            tote_urdf, self._toteB_pos, p.getQuaternionFromEuler([0, 0, 0]), useFixedBase=True
        )

        block_urdf = os.path.join(assets_dir, "obstacles", "block.urdf")
        self.obstacles = [
            p.loadURDF(block_urdf,
                       basePosition=[0, 0.6, 0.9], useFixedBase=True),
            p.loadURDF(block_urdf,
                       basePosition=[0, 0.6, 0.1], useFixedBase=True),
            p.loadURDF(block_urdf,
                       basePosition=[0.45, 0.6, 0.5], useFixedBase=True)
        ]

        self._construct_fast = self._restore_poses is not None
        lo, hi = p.getAABB(self._toteA_id)
        tx = float(self._rng.uniform(lo[0] + 0.10, hi[0] - 0.10))
        ty = float(self._rng.uniform(lo[1] + 0.10, hi[1] - 0.10))
        hit = p.rayTest([tx, ty, 0.5], [tx, ty, -0.1])[0]
        floor_top = float(hit[3][2]) if hit[0] == self._toteA_id else 0.0168
        self._target_body_id = p.loadURDF(target_urdf, [tx, ty, floor_top + 0.0125 + 0.001],
                                          p.getQuaternionFromEuler([np.pi / 2, 0, 0]), useFixedBase=False)
        p.changeVisualShape(self._target_body_id, -1, rgbaColor=[0.85, 0.1, 0.1, 1.0])
        p.changeDynamics(self._target_body_id, -1, linearDamping=0.1, angularDamping=0.2)

        self._objects_body_ids = []
        self._object_colors = get_tableau_palette()
        self._build_avalanche_pile(low_friction=low_friction)
        for _ in range(int(settle_steps)):
            self.step_simulation(1)
        self.settle_until_quiescent()
        if self._construct_fast:
            self._construct_fast = False
            self._apply_saved_poses(self._restore_poses)

    def save_poses(self, path: str) -> None:
        bodies = [int(self._target_body_id)] + [int(b) for b in self._objects_body_ids]
        out = {"bodies": [], "settle": getattr(self, "_settle_report", None)}
        for b in bodies:
            pos, orn = p.getBasePositionAndOrientation(b)
            out["bodies"].append({"id": b, "pos": [float(x) for x in pos], "orn": [float(x) for x in orn]})
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        json.dump(out, open(path, "w"))

    def _apply_saved_poses(self, path: str) -> None:
        saved = json.load(open(path))["bodies"]
        bodies = [int(self._target_body_id)] + [int(b) for b in self._objects_body_ids]
        if len(saved) != len(bodies) or any(int(r["id"]) != b for r, b in zip(saved, bodies)):
            raise RuntimeError(f"scene cache {path} does not match this build ({len(saved)} vs {len(bodies)} bodies)")
        for r, b in zip(saved, bodies):
            p.resetBasePositionAndOrientation(b, r["pos"], r["orn"])
            p.resetBaseVelocity(b, [0, 0, 0], [0, 0, 0])
        self.step_simulation(240)
        self._settle_report = self.settle_until_quiescent()
        self._settle_report["restored_from"] = path

    def settle_until_quiescent(self, move_tol: float = 5e-4, window_steps: int = 240,
                               quiet_windows: int = 2, max_steps: int = 14400) -> dict:
        ids = list(getattr(self, "_objects_body_ids", []) or [])
        if not ids:
            return {"steps": 0, "quiescent": True, "max_move": 0.0}
        prev = {b: np.array(p.getBasePositionAndOrientation(b)[0]) for b in ids}
        done, quiet, last_move = 0, 0, 0.0
        while done < max_steps:
            self.step_simulation(window_steps)
            done += window_steps
            cur = {b: np.array(p.getBasePositionAndOrientation(b)[0]) for b in ids}
            last_move = max(float(np.linalg.norm(cur[b] - prev[b])) for b in ids)
            prev = cur
            quiet = quiet + 1 if last_move < move_tol else 0
            if quiet >= quiet_windows:
                break
        self._settle_report = {"steps": done, "quiescent": quiet >= quiet_windows,
                               "max_move": last_move}
        return self._settle_report

    def load_gripper(self):
        if self._gripper_body_id is not None:
            return
        gripper_urdf = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "gripper", "robotiq_2f_85.urdf")
        self._gripper_body_id = p.loadURDF(gripper_urdf)
        p.resetBasePositionAndOrientation(self._gripper_body_id, [0.5, 0.1, 0.2],
                                          p.getQuaternionFromEuler([np.pi, 0, 0]))
        p.createConstraint(self.robot_body_id, self.robot_end_effector_link_index,
                           self._gripper_body_id, 0,
                           jointType=p.JOINT_FIXED, jointAxis=[0, 0, 0],
                           parentFramePosition=[0, 0, 0],
                           childFramePosition=self._robot_tool_offset,
                           childFrameOrientation=p.getQuaternionFromEuler([0, 0, np.pi / 2]))
        for i in range(p.getNumJoints(self._gripper_body_id)):
            p.changeDynamics(self._gripper_body_id, i, lateralFriction=1.0, spinningFriction=1.0,
                             rollingFriction=0.0001, frictionAnchor=True)
        self.step_simulation(1e3)
        self._calibrate_gripper_kinematics()

    _GRIPPER_TABLE_ANGLES = tuple(round(0.05 * i, 2) for i in range(17))

    def _calibrate_gripper_kinematics(self):
        g = self._gripper_body_id
        n = p.getNumJoints(g)
        self._gripper_kin_table = {}
        for ang in self._GRIPPER_TABLE_ANGLES:
            p.setJointMotorControl2(g, 1, p.POSITION_CONTROL, targetPosition=ang,
                                    force=200, maxVelocity=1.0)
            self.step_simulation(300)
            self._gripper_kin_table[ang] = [p.getJointState(g, j)[0] for j in range(n)]
        p.setJointMotorControl2(g, 1, p.VELOCITY_CONTROL, targetVelocity=-2.0, force=200)
        self.step_simulation(400)

    def gripper_driver_angle_for_gap(self, inner_gap_m: float) -> float:
        angle = (0.0808 - float(inner_gap_m)) / 0.1033
        return max(0.0, min(0.80, angle))

    def gripper_joint_positions(self):
        g = self._gripper_body_id
        if g is None:
            return []
        return [p.getJointState(g, j)[0] for j in range(p.getNumJoints(g))]

    def set_gripper_joints_kinematic(self, inner_gap_m: float):
        g = self._gripper_body_id
        table = getattr(self, "_gripper_kin_table", None)
        if g is None or not table:
            return
        angle = self.gripper_driver_angle_for_gap(inner_gap_m)
        keys = sorted(table)
        lo = max(k for k in keys if k <= angle + 1e-9)
        hi = min(k for k in keys if k >= angle - 1e-9)
        t = 0.0 if hi == lo else (angle - lo) / (hi - lo)
        for j, (a, b) in enumerate(zip(table[lo], table[hi])):
            p.resetJointState(g, j, (1 - t) * a + t * b)

    def restore_gripper_joints(self, positions):
        g = self._gripper_body_id
        if g is None:
            return
        for j, q in enumerate(positions):
            p.resetJointState(g, j, q)

    def move_joints(self, target_joint_state, speed=0.1, timeout: float = 5.0,
                     pos_tol: float = 0.01, max_velocity: Optional[float] = None) -> MotionResult:
        assert len(self._robot_joint_indices) == len(target_joint_state)
        kp = max(float(speed), 0.03)

        vmax = self.DEFAULT_MAX_JOINT_VELOCITY if max_velocity is None else float(max_velocity)
        start = [p.getJointState(self.robot_body_id, j)[0] for j in self._robot_joint_indices]
        delta = [t - s for t, s in zip(target_joint_state, start)]
        dt = 1.0 / 240.0
        n_ramp = int(math.ceil(max(abs(d) for d in delta) / (vmax * dt))) if vmax > 0 else 0
        ramp_i = 0

        def _command(frac):
            sp = [s + d * frac for s, d in zip(start, delta)]
            p.setJointMotorControlArray(
                self.robot_body_id, self._robot_joint_indices, p.POSITION_CONTROL,
                sp, positionGains=kp * np.ones(len(self._robot_joint_indices)),
            )

        _command(1.0 if n_ramp <= 1 else 1.0 / n_ramp)

        t0 = self.now()
        curr = list(target_joint_state)
        while True:
            try:
                curr = [p.getJointState(self.robot_body_id, j)[0]
                        for j in self._robot_joint_indices]
            except Exception:
                return MotionResult(reached=False, elapsed=self.now() - t0,
                                     max_joint_error=float("inf"),
                                     final_joints=list(curr), timed_out=True)

            max_err = max(abs(curr[i] - target_joint_state[i])
                          for i in range(len(self._robot_joint_indices)))
            elapsed = self.now() - t0
            if max_err <= float(pos_tol):
                return MotionResult(reached=True, elapsed=elapsed,
                                     max_joint_error=float(max_err),
                                     final_joints=list(curr), timed_out=False)

            if elapsed > float(timeout):
                print(f"Timeout: >{timeout}s to reach target (max_err={max_err:.4f} rad, tol={pos_tol})")
                return MotionResult(reached=False, elapsed=elapsed,
                                     max_joint_error=float(max_err),
                                     final_joints=list(curr), timed_out=True)

            self.step_simulation(1)
            if ramp_i < n_ramp:
                ramp_i += 1
                _command(min(1.0, (ramp_i + 1) / n_ramp) if n_ramp > 1 else 1.0)

    def move_tool(self, position, orientation, speed=0.1, timeout: float = 5.0,
                  pos_tol: float = 0.01) -> MotionResult:
        target_joint_state = p.calculateInverseKinematics(
            self.robot_body_id, self.robot_end_effector_link_index,
            position, orientation,
            maxNumIterations=200, residualThreshold=1e-4
        )
        return self.move_joints(target_joint_state, speed=speed, timeout=timeout, pos_tol=pos_tol)


    def close_gripper(self):
        if self._gripper_body_id is None:
            return None
        p.setJointMotorControl2(self._gripper_body_id, 1, p.VELOCITY_CONTROL,
                                targetVelocity=2.0, force=200)
        self.step_simulation(4e2)
        try:
            return p.getJointState(self._gripper_body_id, 1)[0]
        except Exception:
            return None

    def hold_gripper_gently(self):
        if self._gripper_body_id is None:
            return
        try:
            cur_angle = p.getJointState(self._gripper_body_id, 1)[0]
        except Exception:
            return
        p.setJointMotorControl2(self._gripper_body_id, 1, p.POSITION_CONTROL,
                                targetPosition=cur_angle, positionGain=0.9,
                                velocityGain=1.0, force=200)

    def set_gripper_opening(self, inner_gap_m: float, settle_steps: int = 300):
        if self._gripper_body_id is None:
            return None
        angle = (0.0808 - float(inner_gap_m)) / 0.1033
        angle = max(0.0, min(0.80, angle))
        p.setJointMotorControl2(self._gripper_body_id, 1, p.POSITION_CONTROL,
                                targetPosition=angle, force=200, maxVelocity=1.0)
        self.step_simulation(int(settle_steps))
        try:
            return p.getJointState(self._gripper_body_id, 1)[0]
        except Exception:
            return None

    def open_gripper(self):
        if self._gripper_body_id is None:
            return None
        p.setJointMotorControl2(self._gripper_body_id, 1, p.VELOCITY_CONTROL,
                                targetVelocity=-2.0, force=200)
        self.step_simulation(4e2)
        try:
            return p.getJointState(self._gripper_body_id, 1)[0]
        except Exception:
            return None


    def now(self) -> float:
        return float(self._sim_steps) / 240.0

    def step_simulation(self, num_steps):
        if getattr(self, "_construct_fast", False):
            return
        for _ in range(int(num_steps)):
            p.stepSimulation()
            self._sim_steps += 1

            if self._gripper_body_id is None:
                continue

            if not p.isConnected():
                self._gripper_body_id = None
                continue

            try:
                num_joints = p.getNumJoints(self._gripper_body_id)
                if num_joints <= 0:
                    self._gripper_body_id = None
                    continue

                gp = np.array(
                    [p.getJointState(self._gripper_body_id, i)[0]
                     for i in range(num_joints)]
                )

                p.setJointMotorControlArray(
                    self._gripper_body_id,
                    [6, 3, 8, 5, 10],
                    p.POSITION_CONTROL,
                    [gp[1], -gp[1], -gp[1], gp[1], gp[1]],
                    positionGains=0.3 * np.ones(5)
                )
            except Exception:
                self._gripper_body_id = None
                continue


    def _build_avalanche_pile(self, low_friction):
        tpos = np.array(p.getBasePositionAndOrientation(self._target_body_id)[0])
        amin, amax = p.getAABB(self._toteA_id)
        margin = 0.055
        xlo, xhi = float(amin[0]) + margin, float(amax[0]) - margin
        ylo, yhi = float(amin[1]) + margin, float(amax[1]) - margin
        floor_z = 0.0168
        idx = 0
        sample_spec = build_from_spec = diverse_colors = None
        if self._heterogeneous:
            from rubble_generator import sample_rubble_spec as sample_spec
            from rubble_generator import build_rubble_from_spec as build_from_spec
            from rubble_generator import get_diverse_palette
            diverse_colors = get_diverse_palette(32)
        n_batches = max(1, int(np.ceil(self._aval_count / max(1, self._aval_batch))))
        made = 0
        for b in range(n_batches):
            batch_xy = []
            for _ in range(min(self._aval_batch, self._aval_count - made)):
                for _try in range(60):
                    if b < self._aval_bury_batches:
                        r = float(self._aval_radius * np.sqrt(self._rng.random()))
                        th = float(self._rng.uniform(0.0, 2 * np.pi))
                        xy = tpos[:2] + r * np.array([np.cos(th), np.sin(th)])
                    else:
                        xy = np.array([self._rng.uniform(xlo, xhi), self._rng.uniform(ylo, yhi)])
                    xy[0] = float(np.clip(xy[0], xlo, xhi))
                    xy[1] = float(np.clip(xy[1], ylo, yhi))
                    if all(np.linalg.norm(xy - q) > 0.052 for q in batch_xy):
                        batch_xy.append(np.array(xy, dtype=float))
                        break
            if not batch_xy:
                continue
            tops = []
            for xy in batch_xy:
                hit = p.rayTest([float(xy[0]), float(xy[1]), 0.9], [float(xy[0]), float(xy[1]), -0.05])[0]
                tops.append(float(hit[3][2]) if int(hit[0]) >= 0 else floor_z)
            z_drop = max(max(tops), floor_z) + self._aval_height
            for xy in batch_xy:
                t = np.deg2rad(self._aval_tilt_deg)
                euler = [float(self._rng.uniform(-t, t)), float(self._rng.uniform(-t, t)),
                         float(self._rng.uniform(-np.pi, np.pi))]
                orn = p.getQuaternionFromEuler(euler)
                if self._heterogeneous:
                    spec = sample_spec(self._rng, max_horizontal=0.040)
                    rgba = (*diverse_colors[idx % len(diverse_colors)], 1.0)
                    bid = build_from_spec(spec, [float(xy[0]), float(xy[1]), float(z_drop)], orn, color=rgba)
                    self._objects_body_ids.append(bid)
                    p.changeDynamics(bid, -1, lateralFriction=low_friction, frictionAnchor=True)
                else:
                    bid = p.loadURDF(self._cube_urdf, basePosition=[float(xy[0]), float(xy[1]), float(z_drop)],
                                     baseOrientation=orn, useFixedBase=False)
                    self._objects_body_ids.append(bid)
                    col = self._object_colors[idx % len(self._object_colors)]
                    p.changeVisualShape(bid, -1, rgbaColor=(*col, 1.0))
                    p.changeDynamics(bid, -1, lateralFriction=low_friction,
                                     spinningFriction=0.005, rollingFriction=0.005,
                                     linearDamping=0.05, angularDamping=0.1,
                                     frictionAnchor=True)
                idx += 1
                made += 1
            self.step_simulation(150)


    def get_ids(self):
        ids = {
            "plane": self._plane_id,
            "ur5": self.robot_body_id,
            "mount": self._mount_body_id,
            "toteA": self._toteA_id,
            "toteB": self._toteB_id,
            "obstacles": list(self.obstacles),
            "cubes": list(self._objects_body_ids),
            "gripper": self._gripper_body_id,
            "target": self._target_body_id,
        }
        return ids


def get_tableau_palette():
    palette = np.array(
        [
            [78, 121, 167],
            [242, 142, 43],
            [225, 87, 89],
            [118, 183, 178],
            [89, 161, 79],
            [237, 201, 72],
            [176, 122, 161],
            [255, 157, 167],
            [118, 183, 178],
            [186, 176, 172],
        ],
        dtype=np.float64
    )
    return palette / 255.0
