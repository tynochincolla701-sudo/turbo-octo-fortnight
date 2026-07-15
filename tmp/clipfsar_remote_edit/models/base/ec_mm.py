"""Evidence-calibrated mismatch penalty for shot-wise OTAM distances."""

from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class ECMM(nn.Module):
    """Add a stage-mismatch penalty without ever lowering visual distances."""

    def __init__(
        self,
        dim: int,
        num_stages: int = 3,
        lambda_raw_init: float = -8.0,
        lambda_max: float = 0.5,
        normalization_eps: float = 1e-6,
        gate_raw_init: Optional[float] = None,
        gate_max: Optional[float] = None,
        use_task_context: bool = False,
        **unused_legacy_kwargs,
    ) -> None:
        super().__init__()
        del unused_legacy_kwargs
        if use_task_context:
            raise ValueError("Corrected EC-MM does not implement an independent Task Aggregator")
        self.dim = int(dim)
        self.num_stages = int(num_stages)
        self.lambda_max = float(lambda_max if gate_max is None else gate_max)
        init = float(lambda_raw_init if gate_raw_init is None else gate_raw_init)
        self.lambda_raw = nn.Parameter(torch.tensor(init))
        self.normalization_eps = float(normalization_eps)

    @property
    def lambda_global(self) -> torch.Tensor:
        return self.lambda_max * torch.sigmoid(self.lambda_raw)

    @property
    def global_strength(self) -> torch.Tensor:
        return self.lambda_global

    def _ensure_shot_distance(self, base_distance: torch.Tensor) -> tuple[torch.Tensor, bool]:
        if base_distance.ndim == 5:
            return base_distance, False
        if base_distance.ndim == 4:
            return base_distance.unsqueeze(2), True
        raise ValueError("base_distance must have shape [B,N,K,T,T] or [B,N,T,T]")

    def _ensure_support_assignment(
        self, support_stage_assignment: torch.Tensor, num_shots: int
    ) -> torch.Tensor:
        if support_stage_assignment.ndim == 4:
            return support_stage_assignment.float()
        if support_stage_assignment.ndim == 3:
            return support_stage_assignment.float().unsqueeze(1).expand(-1, num_shots, -1, -1)
        raise ValueError("support_stage_assignment must be [N,K,T,S] or [N,T,S]")

    def _compatibility(
        self,
        base_distance: torch.Tensor,
        stage_weights: torch.Tensor,
        support_stage_assignment: torch.Tensor,
        query_stage_assignment: torch.Tensor,
    ) -> torch.Tensor:
        bsz, num_classes, num_shots, q_time, s_time = base_distance.shape
        support_assignment = self._ensure_support_assignment(
            support_stage_assignment, num_shots
        )
        query_assignment = query_stage_assignment.float()
        if query_assignment.shape != (bsz, num_classes, q_time, self.num_stages):
            raise ValueError("query_stage_assignment has an incompatible shape")
        if support_assignment.shape != (num_classes, num_shots, s_time, self.num_stages):
            raise ValueError("support_stage_assignment has an incompatible shape")
        if stage_weights.shape != (num_classes, self.num_stages):
            raise ValueError("stage_weights must have shape [N,S]")
        alpha = stage_weights.float().clamp_min(0.0)
        return torch.einsum("bnis,nkjs,ns->bnkij", query_assignment, support_assignment, alpha)

    def _normalized_mismatch_penalty(self, compatibility: torch.Tensor) -> torch.Tensor:
        mean_m = compatibility.mean(dim=(-1, -2), keepdim=True)
        penalty = F.relu(mean_m - compatibility)
        denom = penalty.mean(dim=(-1, -2), keepdim=True)
        normalized = torch.where(
            denom > self.normalization_eps,
            penalty / denom.clamp_min(self.normalization_eps),
            torch.zeros_like(penalty),
        )
        return normalized

    def forward(
        self,
        query_features: torch.Tensor,
        support_proto: torch.Tensor,
        base_distance: torch.Tensor,
        stage_weights: torch.Tensor,
        stage_text_features: Optional[torch.Tensor] = None,
        semantic_summary: Optional[torch.Tensor] = None,
        support_stage_assignment: Optional[torch.Tensor] = None,
        query_stage_assignment: Optional[torch.Tensor] = None,
        stage_certainty: Optional[torch.Tensor] = None,
    ) -> Dict[str, object]:
        del stage_text_features, semantic_summary
        if support_stage_assignment is None or query_stage_assignment is None:
            raise ValueError("support/query stage assignments are required")
        shot_distance, squeezed = self._ensure_shot_distance(base_distance)
        compatibility = self._compatibility(
            shot_distance, stage_weights, support_stage_assignment, query_stage_assignment
        )
        penalty = self._normalized_mismatch_penalty(compatibility)

        query_real_confidence = query_stage_assignment.float().sum(dim=-1).mean(dim=-1)
        support_assignment = self._ensure_support_assignment(
            support_stage_assignment, shot_distance.shape[2]
        )
        support_real_confidence = support_assignment.float().sum(dim=-1).mean(dim=-1)
        if stage_certainty is None:
            stage_certainty = stage_weights.new_ones(stage_weights.shape[0])
        confidence = torch.sqrt(
            query_real_confidence[:, :, None].clamp_min(0.0)
            * support_real_confidence[None, :, :].clamp_min(0.0)
        )
        pair_lambda = self.lambda_global.to(shot_distance) * stage_certainty.to(shot_distance).view(1, -1, 1)
        pair_lambda = pair_lambda * confidence
        modulation_strength = pair_lambda.unsqueeze(-1).unsqueeze(-1)
        modulated = shot_distance.float() + modulation_strength * penalty
        if torch.any(modulated < shot_distance.float() - 1e-7):
            raise FloatingPointError("EC-MM attempted to lower a visual distance")
        if not torch.isfinite(modulated).all():
            raise FloatingPointError("EC-MM produced non-finite distances")

        if squeezed:
            modulated_out = modulated.squeeze(2).to(dtype=base_distance.dtype)
            compatibility_out = compatibility.squeeze(2)
            penalty_out = penalty.squeeze(2)
            strength_out = modulation_strength.squeeze(2)
        else:
            modulated_out = modulated.to(dtype=base_distance.dtype)
            compatibility_out = compatibility
            penalty_out = penalty
            strength_out = modulation_strength

        diagnostics = {
            "global_strength": self.lambda_global.detach(),
            "penalty_mean": penalty.detach().mean(),
            "penalty_max": penalty.detach().max(),
            "compatibility_mean": compatibility.detach().mean(),
            "compatibility_std": compatibility.detach().std(unbiased=False),
            "modulation_strength_mean": modulation_strength.detach().mean(),
            "distance_delta_mean": (modulated.float() - shot_distance.float()).detach().mean(),
        }
        return {
            "base_distance": base_distance,
            "modulated_distance": modulated_out,
            "stage_compatibility": compatibility_out,
            "mismatch_penalty": penalty_out,
            "modulation_strength": strength_out,
            "compatibility": compatibility_out,
            "penalty": penalty_out,
            "modulation": 1.0 + strength_out * penalty_out,
            "task_context": query_features.new_zeros(0),
            "auxiliary_losses": {},
            "diagnostics": diagnostics,
        }
