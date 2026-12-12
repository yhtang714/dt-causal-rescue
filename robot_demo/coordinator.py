"""The closed loop of the Proposed Method with the arm: observe, rank, check in the digital twin, execute."""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import pybullet as p

from perception.state_analyzer import StateAnalyzer
from causal_core.candidate_set import CorrectedCandidateSet
from decision.causal_policy_agent import CausalPolicyAgent, NO_FEASIBLE_CANDIDATE
from production_robot_controller import ProductionRobotController, GraspRequest, GraspStatus

SETTLE_STEPS = 400

DEFAULT_EXPOSED_THRESH = 0.95

FLATNESS_DOT_THRESH = 0.70


def _is_flat_enough(cube_id: int, thresh: float = FLATNESS_DOT_THRESH) -> bool:
    try:
        _, orn = p.getBasePositionAndOrientation(cube_id)
        rot = p.getMatrixFromQuaternion(orn)
        return max(abs(rot[2]), abs(rot[5]), abs(rot[8])) >= thresh
    except Exception:
        return False


@dataclass
class StepLog:
    step: int
    state: str
    data: Dict[str, Any] = field(default_factory=dict)


@dataclass
class CoordinatorResult:
    seed: int
    exposed_thresh: float
    initial_exposure: float
    final_exposure: float
    steps_completed: int
    successful_placements: int
    failed_attempts: int
    rescue_success: bool
    termination_reason: str
    step_log: List[Dict[str, Any]]
    execution_time: float


class RescueCoordinator:
    """One decision: observe the pile, build the feasible actions, rank them, check the top-ranked ones in the digital
    twin, execute the confirmed or corrected action on the arm, observe again."""

    def __init__(self, sim, controller: Optional[ProductionRobotController] = None,
                 model_path: Optional[str] = None, exposed_thresh: float = DEFAULT_EXPOSED_THRESH,
                 stop_thresh: Optional[float] = None, max_failures_per_block: int = 1, max_steps: int = 24,
                 enable_logging: bool = False, check_settle: int = 120,
                 push_top: int = 4):
        self.sim = sim
        self._push_history = {}
        self._picks_since_push = {}
        self.controller = controller or ProductionRobotController(sim=sim, enable_logging=enable_logging)
        self.analyzer = StateAnalyzer()
        self.candidate_set = CorrectedCandidateSet(sim)
        self.lookahead_settle = int(check_settle)
        self.push_top = int(push_top)
        self.exposed_thresh = float(exposed_thresh)
        self.stop_thresh = float(stop_thresh) if stop_thresh is not None else float(exposed_thresh)
        self.max_failures_per_block = max_failures_per_block
        self.max_steps = max_steps
        self.enable_logging = enable_logging
        self.policy_agent = CausalPolicyAgent(model_path=model_path) if model_path else None
        self._failure_counts: Dict[int, int] = {}
        self._placed: set = set()
        self.step_log: List[StepLog] = []
        self.on_decision = None

    def _log(self, msg: str):
        if self.enable_logging:
            print(f"[coordinator] {msg}")

    def _observe(self, target_id: int, all_cube_ids: List[int]) -> Dict[str, Any]:
        alive = [c for c in all_cube_ids if c not in self._placed]
        state = self.analyzer.analyze(alive, target_id)
        return state

    def _feasible_set(self, state: Dict[str, Any]):
        alive_all = [int(c) for c in state.get("cube_ids", state["graspable_blocks"])]
        alive_graspable = [c for c in alive_all if c not in self._placed]
        blacklisted = {b for b, n in self._failure_counts.items() if n >= self.max_failures_per_block}
        candidates_after_blacklist = [c for c in alive_graspable if c not in blacklisted]

        all_recs = self.candidate_set.evaluate_all(candidates_after_blacklist)
        gate_names = ("C1", "C2", "C3", "C4")
        gate_failures = {int(r.cube_id): r.failed(gate_names) for r in all_recs}
        gated = [int(r.cube_id) for r in all_recs if r.passes(gate_names)]

        in_tote = [c for c in gated if self._inside_pick_tote(c)]
        outside = sorted(set(gated) - set(in_tote))
        if outside:
            self._log(f"  excluded {len(outside)} cube(s) lying outside the pick tote "
                      f"(not part of the pile over the target): {outside}")

        flat = [c for c in in_tote if _is_flat_enough(c)]
        non_flat = sorted(set(in_tote) - set(flat))
        if non_flat:
            self._log(f"  excluded {len(non_flat)} cube(s) tilted beyond 45deg (resting on an "
                      f"edge/corner; outside the measured grasp envelope): {non_flat}")

        clear, descent_blocked = [], {}
        for c in flat:
            ok, info = self.controller.descent_clear_for_any_yaw(c)
            if ok:
                clear.append(c)
            else:
                descent_blocked[c] = info
        if descent_blocked:
            self._log(f"  excluded {len(descent_blocked)} cube(s) whose descent would hit a neighbour "
                      f"(C6): {sorted(descent_blocked)}")

        ordered = sorted(clear)
        push_capable = sorted(int(r.cube_id) for r in all_recs
                              if r.passes(("C1", "C2", "C3")) and self._inside_pick_tote(int(r.cube_id)))
        diagnostics = {
            "push_capable": push_capable,
            "n_options": len(ordered) + len([c for c in push_capable if c not in set(ordered)]),
            "blacklisted_excluded": sorted(blacklisted),
            "gate_failures": {cid: fails for cid, fails in gate_failures.items() if fails},
            "outside_pick_tote_excluded": outside,
            "flatness_excluded": non_flat,
            "descent_blocked_excluded": {int(k): v for k, v in descent_blocked.items()},
            "ordering": "sorted by cube id",
        }
        return ordered, diagnostics

    INEFFECTIVE_PUSH_M = 0.012

    def _push_memory_veto(self, cid: int, dir_index: int):
        hist = self._push_history.get(int(cid))
        if not hist:
            return None
        last_step, last_dir, last_disp = hist[-1]
        from causal_core.actions import PUSH_OPPOSITE as opposite
        if int(dir_index) == opposite.get(int(last_dir), -1) and self._picks_since_push.get(int(cid), 0) < 2:
            return f"would reverse the previous stroke on {cid}"
        same = [h for h in hist if int(h[1]) == int(dir_index)]
        if same and float(same[-1][2]) < self.INEFFECTIVE_PUSH_M and self._picks_since_push.get(int(cid), 0) < 1:
            from causal_core.actions import PUSH_DIR_NAMES
            return f"last {PUSH_DIR_NAMES[int(dir_index) % len(PUSH_DIR_NAMES)]} stroke on {cid} moved it {same[-1][2]*1000:.0f}mm and the pile is unchanged"
        return None

    def check_in_twin(self, decision, state, actions, target_id, all_cube_ids):
        from causal_core.verify import twin_check
        return twin_check(self, self.policy_agent, decision, state, actions, target_id, all_cube_ids)

    def _build_action_set(self, state, feasible, target_id, all_cube_ids):
        from causal_core.access import access_features, occluders_of
        from causal_core.actions import PUSH_DIRS, action_access, action_str, push_candidates
        from causal_core.lookahead import relevance_scores
        from production_robot_controller import PushRequest
        actions = [("pick", int(c)) for c in feasible]
        clear_flags = {}
        try:
            pc = push_candidates(self, state)
            pickable = {int(c) for c in feasible}
            pc = [c for c in pc if int(c) not in pickable]
            if pc and self.push_top > 0:
                alive = [c for c in all_cube_ids if c not in self._placed]
                rel = relevance_scores(self.candidate_set._gate, state, pc, alive)
                for cid in sorted(pc, key=lambda c: -rel[int(c)])[:self.push_top]:
                    for d in range(len(PUSH_DIRS)):
                        veto = self._push_memory_veto(int(cid), d)
                        if veto:
                            self._log(f"  push({cid},{d}) withheld: {veto}")
                            clear_flags[(int(cid), d)] = False
                            continue
                        ok, c7info = self.controller.push_descent_clear(PushRequest(target_id=int(cid), dir_index=d))
                        clear_flags[(int(cid), d)] = bool(c7info.get("column_free", ok)) if isinstance(c7info, dict) else bool(ok)
                        if ok:
                            actions.append(("push", int(cid), d))
        except Exception as e:
            self._log(f"  (push candidates unavailable: {e})")
        occ = occluders_of(state)
        base = access_features(self.candidate_set._gate, sorted({int(a[1]) for a in actions}), occ,
                               alive=[c for c in all_cube_ids if c not in self._placed], state=state)
        by_action = {i: action_access(self, state, a, base, target_id=target_id,
                                      blade_clear=clear_flags.get((int(a[1]), a[2] if a[0] == "push" else -1), True))
                     for i, a in enumerate(actions)}
        if any(str(c).startswith("K_") for c in getattr(self.policy_agent, "feature_cols", [])):
            from causal_core.kinematic import add_kinematic_features
            by_action = add_kinematic_features(self, state, actions, by_action, target_id, all_cube_ids)
        n_push = sum(1 for a in actions if a[0] == "push")
        self._log(f"  action set: {len(actions)-n_push} picks + {n_push} pushes")
        return actions, by_action, action_str

    def _count_actions_fast(self, state, feasible, all_cube_ids) -> int:
        from causal_core.actions import PUSH_DIRS, column_top, push_candidates
        from causal_core.lookahead import relevance_scores
        from production_robot_controller import PushRequest
        n = len(feasible)
        try:
            pickable = {int(c) for c in feasible}
            pc = [c for c in push_candidates(self, state) if int(c) not in pickable]
            if not pc or self.push_top <= 0:
                return n
            alive = [c for c in all_cube_ids if c not in self._placed]
            rel = relevance_scores(self.candidate_set._gate, state, pc, alive)
            lo, hi = self.controller._tray_interior_bounds(int(self.sim.get_ids()["toteA"]))
            m = self.controller._PUSH_WALL_MARGIN
            for cid in sorted(pc, key=lambda c: -rel[int(c)])[:self.push_top]:
                for d in range(len(PUSH_DIRS)):
                    if self._push_memory_veto(int(cid), d):
                        continue
                    pose = self.controller.push_start_pose(PushRequest(target_id=int(cid), dir_index=d))
                    if pose is None:
                        continue
                    sx, sy, sz = pose["start"]
                    if not (lo[0] + m <= sx <= hi[0] - m and lo[1] + m <= sy <= hi[1] - m):
                        continue
                    if column_top(int(cid), d) - float(sz) > self.controller._PUSH_SKID_MAX:
                        continue
                    n += 1
        except Exception as e:
            self._log(f"  (fast action count unavailable: {e})")
        return n

    @staticmethod
    def _snapshot_positions(cube_ids) -> Dict[int, tuple]:
        out = {}
        for c in cube_ids:
            try:
                out[int(c)] = tuple(p.getBasePositionAndOrientation(int(c))[0])
            except Exception:
                pass
        return out

    @staticmethod
    def _pile_disturbance(before: Dict[int, tuple]) -> Dict[str, Any]:
        moved1, moved3, dmax = [], [], 0.0
        per = {}
        for c, pos0 in before.items():
            try:
                pos1 = p.getBasePositionAndOrientation(int(c))[0]
            except Exception:
                continue
            d = float(math.sqrt(sum((pos1[i] - pos0[i]) ** 2 for i in range(3))))
            per[int(c)] = round(d, 4)
            dmax = max(dmax, d)
            if d > 0.01:
                moved1.append(int(c))
            if d > 0.03:
                moved3.append(int(c))
        return {"moved_over_1cm": sorted(moved1), "moved_over_3cm": sorted(moved3),
                "displacement_over_3cm_m": {c: per[c] for c in sorted(moved3)},
                "max_displacement_m": round(dmax, 4), "n_tracked": len(per)}

    def _inside_pick_tote(self, cid: int) -> bool:
        try:
            tote_id = int(self.sim.get_ids()["toteA"])
            bounds = self.controller._tray_interior_bounds(tote_id)
            pos = p.getBasePositionAndOrientation(cid)[0]
        except Exception as e:
            self._log(f"  C0 gate could not evaluate cube {cid} ({e}); excluding it (fail closed)")
            return False
        if bounds is None:
            self._log("  C0 gate: pick tote interior bounds unavailable; excluding all (fail closed)")
            return False
        lo, hi = bounds
        return bool(lo[0] <= pos[0] <= hi[0] and lo[1] <= pos[1] <= hi[1])

    def run(self, target_id: int, seed: int = 0) -> CoordinatorResult:
        from causal_core.access import access_features, occluders_of
        from causal_core.actions import action_str
        from production_robot_controller import PushRequest
        t0 = time.time()
        all_cube_ids = [int(c) for c in self.sim.get_ids().get("cubes", [])]

        state = self._observe(target_id, all_cube_ids)
        initial_exposure = float(state["human_exposure"])
        self._log(f"initial exposure={initial_exposure:.3f}, cubes={len(all_cube_ids)}")

        step = 0
        termination_reason = "max_steps_reached"
        successful = 0
        failed = 0

        while step < self.max_steps:
            state = self._observe(target_id, all_cube_ids)
            current_exposure = float(state["human_exposure"])
            self.step_log.append(StepLog(step, "OBSERVE", {"exposure": current_exposure}))
            if current_exposure >= self.stop_thresh:
                termination_reason = "exposure_threshold_reached"
                break

            feasible, feasible_diag = self._feasible_set(state)
            self.step_log.append(StepLog(step, "FEASIBLE_SET", {"candidates": feasible, **feasible_diag}))
            state["access_features"] = access_features(self.candidate_set._gate, feasible, occluders_of(state),
                                                       alive=[c for c in all_cube_ids if c not in self._placed],
                                                       state=state)
            actions, access_by_action, _ = self._build_action_set(state, feasible, target_id, all_cube_ids)
            if not actions:
                termination_reason = "no_feasible_candidate"
                self._log("no pick and no push remains -- stopping")
                break
            decision = self.policy_agent.select_actions(state, actions, access_by_action)
            index, check = int(decision.chosen_block_id), None
            if index >= 0 and len(actions) > 1:
                index, check = self.check_in_twin(decision, state, actions, target_id, all_cube_ids)
            self.step_log.append(StepLog(step, "RANK", {
                "lookahead": check, "chosen": index, "actions": [action_str(a) for a in actions],
                "all_scores": {int(k): float(v) for k, v in decision.all_scores.items()},
                "reason": decision.reason,
            }))
            if index < 0 or decision.reason == NO_FEASIBLE_CANDIDATE:
                termination_reason = "no_feasible_candidate"
                break
            action = actions[index]
            chosen = int(action[1])
            if self.on_decision is not None:
                self.on_decision(step, state, [action_str(a) for a in actions], index, check)

            self._log(f"step {step}: exposure={current_exposure:.3f}, {len(actions)} actions, chosen={action_str(action)}")
            is_push = (action[0] == "push")
            others_before = self._snapshot_positions([c for c in all_cube_ids if c not in self._placed and c != chosen]
                                                     + [int(target_id)])
            if is_push:
                result = self.controller.execute_push_request(
                    PushRequest(target_id=chosen, dir_index=int(action[2]), timeout=30.0))
            else:
                result = self.controller.execute_grasp_request(
                    GraspRequest(target_id=chosen, timeout=30.0))
            ok = (result.status == GraspStatus.SUCCESS)
            self.step_log.append(StepLog(step, "EXECUTE", {
                "target": chosen, "status": str(result.status), "action": action_str(action),
                "failure_code": str(result.failure_code),
                "pile_disturbance": self._pile_disturbance(others_before),
                "target_displacement_m": getattr(result, "target_displacement_m", None),
            }))

            if ok and is_push:
                successful += 1
                moved = float(getattr(result, "target_displacement_m", 0.0) or 0.0)
                self._push_history.setdefault(chosen, []).append((step, int(action[2]), moved))
                self._picks_since_push[chosen] = 0
            elif ok:
                successful += 1
                self._placed.add(chosen)
                for k in list(self._picks_since_push):
                    self._picks_since_push[k] = self._picks_since_push.get(k, 0) + 1
                for other in list(self._failure_counts):
                    if other != chosen and self._failure_counts[other] > 0:
                        self._failure_counts[other] -= 1
            elif is_push:
                failed += 1
                self._push_history.setdefault(chosen, []).append((step, int(action[2]), 0.0))
                self._picks_since_push[chosen] = 0
                self._log(f"  push failed ({result.failure_code}); that stroke is withheld until the pile changes")
            else:
                failed += 1
                self._failure_counts[chosen] = self._failure_counts.get(chosen, 0) + 1
                self._log(f"  grasp failed ({result.failure_code})")
            self.controller.ready()

            after = self._observe(target_id, all_cube_ids)
            self.step_log.append(StepLog(step, "VERIFY", {
                "target": chosen, "action_success": ok, "exposure_before": current_exposure,
                "exposure_immediately_after": float(after["human_exposure"]),
            }))
            for _ in range(SETTLE_STEPS):
                p.stepSimulation()
            step += 1

        self.controller.home()
        final_exposure = float(self._observe(target_id, all_cube_ids)["human_exposure"])
        return CoordinatorResult(
            seed=seed, exposed_thresh=self.exposed_thresh,
            initial_exposure=initial_exposure, final_exposure=final_exposure,
            steps_completed=step, successful_placements=successful, failed_attempts=failed,
            rescue_success=final_exposure >= self.stop_thresh, termination_reason=termination_reason,
            step_log=[{"step": s.step, "state": s.state, **s.data} for s in self.step_log],
            execution_time=time.time() - t0,
        )
