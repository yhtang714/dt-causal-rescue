"""Loads the ranker checkpoint and scores the feasible actions of a state."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List

import numpy as np
import torch
import torch.nn.functional as F

from causal_core.feature_builder import GraphContext
from decision.causal_attention_transformer import CausalAttentionTransformer

NO_FEASIBLE_CANDIDATE = "NO_FEASIBLE_CANDIDATE"


@dataclass
class DecisionResult:
    chosen_block_id: int
    confidence: float
    all_scores: Dict[int, float]
    reason: str = ""


def graph_context(state: Dict[str, Any]) -> GraphContext:
    graph = state.get("graph", {})
    return GraphContext.build(
        node_features=graph.get("node_features", np.zeros((0, 4))),
        edge_index=graph.get("edge_index", np.zeros((2, 0), dtype=np.int64)),
        node_types=graph.get("node_types", None),
        hammer_node_idx=int(graph.get("hammer_node_idx", -1)),
        cube_id_to_node_idx=graph.get("cube_id_to_node_idx", {}),
    )


class CausalPolicyAgent:
    """The candidate-set attention Transformer (CAT) with the feature scaling stored in its checkpoint."""

    def __init__(self, model_path: str, device: str = "cpu"):
        checkpoint = torch.load(model_path, map_location=device, weights_only=False)
        state_dict = checkpoint["model_state_dict"]
        cfg = checkpoint.get("config", {})
        self.device = device
        self.feature_cols = list(checkpoint["feature_cols"])
        d_model = int(cfg.get("d_model", 128))
        d_ff = int(cfg.get("d_ff", 0)) or next(
            (int(t.shape[0]) for k, t in state_dict.items()
             if k.endswith(".weight") and "ffn" in k and t.dim() == 2 and t.shape[1] == d_model and t.shape[0] != d_model),
            2 * d_model)
        self.model = CausalAttentionTransformer(
            input_dim=len(self.feature_cols), feature_names=self.feature_cols,
            causal_weights=cfg.get("causal_weights"), causal_mode=cfg.get("causal_mode", "all"),
            d_model=d_model, n_heads=int(cfg.get("n_heads", 8)), n_causal_heads=int(cfg.get("n_causal_heads", 2)),
            n_layers=int(cfg.get("n_layers", 4)), d_ff=d_ff, dropout=float(cfg.get("dropout", 0.1)),
            max_candidates=int(cfg.get("max_candidates", 128)),
            mediator_names=list(cfg.get("mediator_names", []) or []),
            use_pos_encoding=bool(cfg.get("cat_pos_encoding", True)),
        )
        self.model.load_state_dict(state_dict, strict=True)
        self.model.to(device)
        self.model.eval()
        scaler = checkpoint["scaler"]
        columns = list(scaler["feature_cols"])
        std = np.asarray(scaler["std"], dtype=np.float32)
        std = np.where(std < float(scaler.get("eps", 1e-6)), 1.0, std).astype(np.float32)
        mean = np.asarray(scaler["mean"], dtype=np.float32)
        self.mean = np.array([mean[columns.index(c)] for c in self.feature_cols], dtype=np.float32)
        self.std = np.array([std[columns.index(c)] for c in self.feature_cols], dtype=np.float32)

    def select_actions(self, state: Dict[str, Any], actions: List[tuple],
                       access_by_action: Dict[int, Dict[str, float]]) -> DecisionResult:
        """Scores of the actions, normalised over the candidate set; the first choice is the highest score."""
        if not actions:
            return DecisionResult(chosen_block_id=-1, confidence=0.0, all_scores={}, reason=NO_FEASIBLE_CANDIDATE)
        ctx = graph_context(state)
        pieces = sorted({int(a[1]) for a in actions})
        occluder_share = state.get("occluder_share", {})
        indirect = state.get("indirect_occluder_contribution", {})
        graspable = set(int(x) for x in state.get("graspable_blocks", pieces))
        rows = []
        for i, action in enumerate(actions):
            feat = ctx.features_for(int(action[1]), occluder_share=occluder_share, indirect_occluder=indirect,
                                    chain=[], graspable_ids=graspable, access=access_by_action.get(i, {}))
            rows.append([feat[col] for col in self.feature_cols])
        x = (np.asarray(rows, dtype=np.float32) - self.mean) / self.std
        with torch.no_grad():
            logits = self.model(torch.tensor(x, dtype=torch.float32).unsqueeze(0).to(self.device),
                                torch.ones(1, len(actions), dtype=torch.float32).to(self.device))
            probs = F.softmax(logits[0, :len(actions)], dim=0)
        best = int(torch.argmax(probs).item())
        return DecisionResult(chosen_block_id=best, confidence=float(probs[best].item()),
                              all_scores={i: float(probs[i].item()) for i in range(len(actions))})
