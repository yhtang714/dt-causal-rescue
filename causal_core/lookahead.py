"""Relevance of a piece for uncovering the target; pushes are offered for the most relevant pieces."""
from __future__ import annotations

from typing import Any, Dict, Iterable, Sequence


from causal_core.access import access_features, occluders_of


def relevance_scores(gate, state: Dict[str, Any], cands: Sequence[int], alive: Iterable[int]) -> Dict[int, float]:
    occ = occluders_of(state)
    acc = access_features(gate, cands, occ, alive=list(alive), state=state)
    out = {}
    for c in cands:
        a = acc.get(int(c), {})
        out[int(c)] = (2.0 * occ.get(int(c), 0.0) + 2.0 * a.get("A_layer_share", 0.0)
                       + a.get("A_over_occ_share", 0.0) + a.get("A_adj_occ_share", 0.0)
                       + a.get("A_frees_occ_clear", 0.0) + a.get("A_frees_occ_gate", 0.0))
    return out
