"""Confirm-or-correct check of the top-ranked actions in the digital twin.

The K first actions of the ranker are applied in the twin from the present state and their delivery is measured:
the change of the exposure plus LAYER_BETA times the reduction of the burial depth, plus a bonus when the target is
exposed. The first choice of the ranker is executed unless it is a trap or another checked action delivers more than
MARGIN above it. When no checked action delivers DIRECT_MIN, the next actions of the ranking are checked as well, and
if the state is still flat the decision is taken on the delivery over two steps.
"""
from __future__ import annotations

from typing import Any, Dict, List, Tuple

import pybullet as p

from causal_core.access import LAYER_BETA, cover_clearance, cover_share_of, occluders_of, value_label
from causal_core.actions import action_str, apply_action, undo_bookkeeping

K = 5
MARGIN = 0.02
TRAP_DE = -0.02
TRAP_DL = -0.10
DIRECT_MIN = 0.02
WIDE_K = 8
TWO_STEP_MAX = 4
TWO_STEP_TOP = 2
GAMMA = 0.7


def delivery(r: Dict[str, Any]) -> float:
    return float(r["dE"] + LAYER_BETA * r["d_layers"] + (0.5 if r.get("done") else 0.0))


def _probe(coord, state, a, k, target, all_cubes, step_fn, e0, occ, feas0, n_opt_b, gate, ref_share, settle):
    clear_b = cover_clearance(gate, ref_share, exclude=[a[1]])
    apply_action(coord, coord.sim, a, step_fn, k=k)
    step_fn(int(settle))
    st2 = coord._observe(target, all_cubes)
    f2, _ = coord._feasible_set(st2)
    n_acts2 = coord._count_actions_fast(st2, sorted(int(c) for c in f2), all_cubes)
    rem = int(a[1]) if a[0] == "pick" else -1
    lab = value_label(e0, float(st2["human_exposure"]), rem, occ, feas0, occluders_of(st2), f2,
                      exposed_thresh=coord.exposed_thresh, state_before=state, state_after=st2,
                      clear_before=clear_b, clear_after=cover_clearance(gate, ref_share, exclude=[a[1]]),
                      n_options_before=n_opt_b, n_options_after=n_acts2)
    trap = (lab["cf_delta_E"] < TRAP_DE or lab["cf_delta_layers"] < TRAP_DL
            or (n_acts2 == 0 and lab["cf_done"] <= 0.0))
    return dict(action=action_str(a), cf_value=float(lab["cf_value"]), dE=float(lab["cf_delta_E"]),
                d_layers=float(lab["cf_delta_layers"]), d_options=float(lab["cf_delta_options"]),
                n_options_after=int(n_acts2), trap=bool(trap), done=bool(lab["cf_done"] > 0)), st2


def twin_check(coord, agent, decision, state, actions, target, all_cubes) -> Tuple[int, Dict[str, Any]]:
    settle = int(coord.lookahead_settle)
    sc = decision.all_scores or {}
    order = sorted(range(len(actions)), key=lambda i: -float(sc.get(i, 0.0)))
    rank_of = {i: r for r, i in enumerate(order)}
    top = order[:K]
    e0 = float(state["human_exposure"])
    occ = occluders_of(state)
    gate = coord.candidate_set._gate
    ref_share = cover_share_of(state)
    feas0 = sorted(int(a[1]) for a in actions if a[0] == "pick")
    n_opt_b = len(actions)
    step_fn = lambda n: [p.stepSimulation() for _ in range(int(n))]
    placed_backup = set(coord._placed)
    hist_backup = {k: list(v) for k, v in coord._push_history.items()}
    results: Dict[int, Dict[str, Any]] = {}
    after: Dict[int, Tuple[int, Dict[str, Any]]] = {}
    n_probes = 0

    def restore(sid):
        p.restoreState(sid)
        p.removeState(sid)
        coord._placed = set(placed_backup)
        coord._push_history = {k: list(v) for k, v in hist_backup.items()}

    def probe_all(idx_list, widened=False):
        nonlocal n_probes
        for i in idx_list:
            a = actions[i]
            sid = p.saveState()
            try:
                r, st2 = _probe(coord, state, a, i, target, all_cubes, step_fn, e0, occ, feas0, n_opt_b, gate,
                                ref_share, settle)
                after[i] = (p.saveState(), st2)
                r["rank_score"] = float(sc.get(i, 0.0))
                r["rank"] = int(rank_of[i])
                if widened:
                    r["widened"] = True
                results[i] = r
                n_probes += 1
            finally:
                undo_bookkeeping(coord, a)
                restore(sid)

    probe_all(top)
    ok = [i for i in top if not results[i]["trap"]]
    pool = ok if ok else list(top)
    widened = False
    if max(delivery(results[i]) for i in pool) < DIRECT_MIN and len(actions) > len(top):
        extra = [i for i in order if i not in top][:max(0, WIDE_K - len(top))]
        if extra:
            probe_all(extra, widened=True)
            top = list(top) + extra
            ok = [i for i in top if not results[i]["trap"]]
            pool = ok if ok else list(top)
            widened = True

    def confirm_or_correct(values: Dict[int, float], cand: List[int]) -> int:
        best = max(cand, key=lambda i: (values[i], results[i]["cf_value"]))
        first = order[0]
        if first in cand and values[first] >= values[best] - MARGIN:
            return first
        return best

    def continue_from(i):
        nonlocal n_probes
        a = actions[i]
        sid = p.saveState()
        try:
            p.restoreState(after[i][0])
            st2 = after[i][1]
            coord._placed = set(placed_backup) | ({int(a[1])} if a[0] == "pick" else set())
            e1 = float(st2["human_exposure"])
            f2, _ = coord._feasible_set(st2)
            acts2, access2, _ = coord._build_action_set(st2, sorted(int(c) for c in f2), target, all_cubes)
            best2, best2_str = 0.0, None
            if acts2 and e1 < coord.exposed_thresh:
                dec2 = agent.select_actions(st2, acts2, access2)
                sc2 = dec2.all_scores or {}
                for j in sorted(range(len(acts2)), key=lambda j: -float(sc2.get(j, 0.0)))[:TWO_STEP_TOP]:
                    sid2 = p.saveState()
                    try:
                        apply_action(coord, coord.sim, acts2[j], step_fn, k=20 + j)
                        step_fn(settle)
                        n_probes += 1
                        st3 = coord._observe(target, all_cubes)
                        d2 = (float(st3["human_exposure"]) - e1
                              + LAYER_BETA * (float(st2.get("burial_depth_mean", 0.0)) - float(st3.get("burial_depth_mean", 0.0)))
                              + (0.5 if float(st3["human_exposure"]) >= coord.exposed_thresh > e1 else 0.0))
                        if d2 > best2:
                            best2, best2_str = d2, action_str(acts2[j])
                    finally:
                        undo_bookkeeping(coord, acts2[j])
                        p.restoreState(sid2)
                        p.removeState(sid2)
            return dict(direct2=float(best2), via=best2_str, value=float(delivery(results[i]) + GAMMA * best2))
        finally:
            undo_bookkeeping(coord, a)
            restore(sid)

    stuck = max(delivery(results[i]) for i in pool) < DIRECT_MIN
    if not stuck:
        best = confirm_or_correct({i: delivery(results[i]) for i in pool}, pool)
    else:
        pool = sorted(pool, key=lambda i: -results[i]["cf_value"])[:TWO_STEP_MAX]
        for i in pool:
            results[i]["two_step"] = continue_from(i)
        best = confirm_or_correct({i: results[i]["two_step"]["value"] for i in pool}, pool)
    for sid_after, _ in after.values():
        p.removeState(sid_after)
    first = order[0]
    info = dict(k=len(top), verified={int(i): results[i] for i in results}, chosen=int(best), ranker_top=int(first),
                overrode_ranker=bool(best != first), all_traps=not ok, stuck=bool(stuck), widened=widened,
                n_probes=int(n_probes), n_traps=int(sum(1 for r in results.values() if r["trap"])),
                top_trapped=bool(results[first]["trap"]), exec_rank=int(rank_of[best]),
                direct_exec=delivery(results[best]), direct_top=delivery(results[first]),
                direct_best=float(max(delivery(results[i]) for i in results)), n_actions=len(actions))
    return int(best), info
