"""Evidence-calibrated stage semantics for the corrected EC-SASE route."""

from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


def _assert_finite(name: str, tensor: torch.Tensor) -> None:
    if not torch.isfinite(tensor).all():
        raise FloatingPointError(f"{name} contains non-finite values")


def _safe_weighted_mean(values: torch.Tensor, weights: torch.Tensor, dim: int) -> torch.Tensor:
    numerator = (values * weights).sum(dim=dim)
    denominator = weights.sum(dim=dim).clamp_min(1e-6)
    return numerator / denominator


class StageContextAdapter(nn.Identity):
    """Compatibility placeholder.

    The corrected method does not use a trainable stage context adapter.  This
    identity class keeps old imports/config paths from failing while making the
    new no-adapter behavior explicit.
    """


class ECSASE(nn.Module):
    """Assign raw visual frames to ordered stage anchors plus a null anchor."""

    def __init__(
        self,
        stage_text_train: torch.Tensor,
        stage_text_test: torch.Tensor,
        dim: int,
        num_stages: int = 3,
        null_text_train: Optional[torch.Tensor] = None,
        null_text_test: Optional[torch.Tensor] = None,
        position_prior_weight: float = 0.5,
        position_prior_sigma: float = 0.35,
        assignment_temperature: float = 0.07,
        dirichlet_prior: float = 1.0,
        semantic_scale: float = 8.0,
        use_stability: bool = True,
        **unused_legacy_kwargs,
    ) -> None:
        super().__init__()
        if int(num_stages) != 3:
            raise ValueError("Corrected EC-SASE requires exactly S=3 stages")
        for name, bank in (("train", stage_text_train), ("test", stage_text_test)):
            if bank.ndim != 3 or bank.shape[1:] != (num_stages, dim):
                raise ValueError(
                    f"{name} stage bank must have shape [classes,{num_stages},{dim}], "
                    f"got {tuple(bank.shape)}"
                )
            _assert_finite(f"{name} stage bank", bank)

        if null_text_train is None:
            null_text_train = stage_text_train.float().mean(dim=(0, 1))
        if null_text_test is None:
            null_text_test = stage_text_test.float().mean(dim=(0, 1))
        for name, null_anchor in (("train", null_text_train), ("test", null_text_test)):
            if null_anchor.ndim != 1 or null_anchor.shape[0] != dim:
                raise ValueError(f"{name} null anchor must have shape [{dim}], got {tuple(null_anchor.shape)}")
            _assert_finite(f"{name} null anchor", null_anchor)

        self.dim = int(dim)
        self.num_stages = int(num_stages)
        self.position_prior_weight = float(position_prior_weight)
        self.position_prior_sigma = max(float(position_prior_sigma), 1e-4)
        self.assignment_temperature = max(float(assignment_temperature), 1e-4)
        self.margin_temperature = max(float(unused_legacy_kwargs.get("margin_temperature", 0.07)), 1e-4)
        self.dirichlet_prior = max(float(dirichlet_prior), 1e-6)
        self.dynamic_reliability = bool(unused_legacy_kwargs.get("dynamic_reliability", True))
        self.semantic_scale = float(semantic_scale)
        self.use_stability = bool(use_stability)
        self.use_coverage = bool(unused_legacy_kwargs.get("use_coverage", True))
        self.use_confidence = bool(unused_legacy_kwargs.get("use_confidence", True))
        self.use_discriminativeness = bool(
            unused_legacy_kwargs.get("use_discriminativeness", True)
        )
        self.assignment_mode = str(unused_legacy_kwargs.get("assignment_mode", "soft")).lower()
        if self.assignment_mode not in {"soft", "hard"}:
            raise ValueError("assignment_mode must be 'soft' or 'hard'")
        del unused_legacy_kwargs
        self.evidence_bias = nn.Parameter(torch.tensor(-4.0))
        self.evidence_weight_raw = nn.Parameter(torch.tensor([0.0, -1.0, -1.0, 0.0]))
        self.register_buffer("stage_text_train", F.normalize(stage_text_train.float(), dim=-1))
        self.register_buffer("stage_text_test", F.normalize(stage_text_test.float(), dim=-1))
        self.register_buffer("null_text_train", F.normalize(null_text_train.float(), dim=-1))
        self.register_buffer("null_text_test", F.normalize(null_text_test.float(), dim=-1))

    def _stage_bank(self) -> torch.Tensor:
        return self.stage_text_train if self.training else self.stage_text_test

    def _null_anchor(self) -> torch.Tensor:
        return self.null_text_train if self.training else self.null_text_test

    def _position_prior(self, num_frames: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        if num_frames == 1:
            frame_positions = torch.full((1,), 0.5, device=device, dtype=dtype)
        else:
            frame_positions = torch.linspace(0.0, 1.0, num_frames, device=device, dtype=dtype)
        stage_ids = torch.arange(self.num_stages, device=device, dtype=dtype)
        centers = (stage_ids + 0.5) / float(self.num_stages)
        return -((frame_positions[:, None] - centers[None, :]).square()) / (
            2.0 * self.position_prior_sigma**2
        )

    def _hard_real_assignment(self, num_frames: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        frame_ids = torch.arange(num_frames, device=device)
        stage_ids = torch.div(frame_ids * self.num_stages, num_frames, rounding_mode="floor")
        stage_ids = stage_ids.clamp_max(self.num_stages - 1)
        return F.one_hot(stage_ids, num_classes=self.num_stages).to(dtype=dtype)

    def _select_stage_text(self, episode_class_ids: torch.Tensor, device: torch.device) -> torch.Tensor:
        bank = self._stage_bank()
        if episode_class_ids.ndim != 1:
            raise ValueError("episode_class_ids must have shape [N]")
        if episode_class_ids.numel() == 0:
            raise ValueError("episode_class_ids cannot be empty")
        if episode_class_ids.min().item() < 0 or episode_class_ids.max().item() >= bank.shape[0]:
            raise IndexError("episode_class_ids contains an id outside the active stage bank")
        return bank[episode_class_ids.long()].to(device=device)

    def _assign_support(self, support_raw: torch.Tensor, stage_text: torch.Tensor) -> torch.Tensor:
        if support_raw.ndim != 4:
            raise ValueError("support_raw must have shape [N,K,T,d]")
        n_cls, _, num_frames, dim = support_raw.shape
        if n_cls != stage_text.shape[0] or dim != self.dim:
            raise ValueError("support_raw shape is incompatible with stage_text or EC-SASE dim")
        if self.assignment_mode == "hard":
            real = self._hard_real_assignment(num_frames, support_raw.device, support_raw.dtype)
            real = real.view(1, 1, num_frames, self.num_stages).expand(
                n_cls, support_raw.shape[1], -1, -1
            )
            null = real.new_zeros(n_cls, support_raw.shape[1], num_frames, 1)
            return torch.cat([real, null], dim=-1)
        visual = F.normalize(support_raw.float(), dim=-1)
        real_cosine = torch.einsum("nktd,nsd->nkts", visual, stage_text.float())
        prior = self._position_prior(num_frames, support_raw.device, real_cosine.dtype)
        real_logits = (real_cosine + self.position_prior_weight * prior.view(1, 1, num_frames, -1))
        real_logits = real_logits / self.assignment_temperature
        null_anchor = self._null_anchor().to(device=support_raw.device, dtype=visual.dtype)
        null_logits = torch.einsum("nktd,d->nkt", visual, null_anchor)
        null_logits = (null_logits / self.assignment_temperature).unsqueeze(-1)
        assignment = torch.cat([real_logits, null_logits], dim=-1).softmax(dim=-1)
        _assert_finite("support assignment", assignment)
        return assignment

    def _assign_query(self, query_raw: torch.Tensor, stage_text: torch.Tensor) -> torch.Tensor:
        if query_raw.ndim != 3:
            raise ValueError("query_raw must have shape [Bq,T,d]")
        _, num_frames, dim = query_raw.shape
        if dim != self.dim:
            raise ValueError("query_raw feature dimension is incompatible with EC-SASE dim")
        if self.assignment_mode == "hard":
            real = self._hard_real_assignment(num_frames, query_raw.device, query_raw.dtype)
            real = real.view(1, 1, num_frames, self.num_stages).expand(
                query_raw.shape[0], stage_text.shape[0], -1, -1
            )
            null = real.new_zeros(query_raw.shape[0], stage_text.shape[0], num_frames, 1)
            return torch.cat([real, null], dim=-1)
        visual = F.normalize(query_raw.float(), dim=-1)
        real_cosine = torch.einsum("btd,nsd->bnts", visual, stage_text.float())
        prior = self._position_prior(num_frames, query_raw.device, real_cosine.dtype)
        real_logits = (real_cosine + self.position_prior_weight * prior.view(1, 1, num_frames, -1))
        real_logits = real_logits / self.assignment_temperature
        null_anchor = self._null_anchor().to(device=query_raw.device, dtype=visual.dtype)
        null_logits = torch.einsum("btd,d->bt", visual, null_anchor)
        null_logits = (null_logits / self.assignment_temperature).view(query_raw.shape[0], 1, num_frames, 1)
        null_logits = null_logits.expand(-1, stage_text.shape[0], -1, -1)
        assignment = torch.cat([real_logits, null_logits], dim=-1).softmax(dim=-1)
        _assert_finite("query assignment", assignment)
        return assignment

    def _stage_representations(
        self, support_raw: torch.Tensor, assignment_all: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        real_assignment = assignment_all[..., : self.num_stages].float()
        frame_features = F.normalize(support_raw.float(), dim=-1)
        assignment_sum = real_assignment.sum(dim=2).clamp_min(1e-6)
        mass = real_assignment.mean(dim=2)
        numerator = torch.einsum("nkts,nktd->nksd", real_assignment, frame_features)
        stage_feature = F.normalize(numerator / assignment_sum.unsqueeze(-1), dim=-1)
        purity = real_assignment.square().sum(dim=2) / assignment_sum
        _assert_finite("support stage features", stage_feature)
        return stage_feature, mass, purity

    def _aggregate_class_stage_features(
        self,
        support_stage_features: torch.Tensor,
        stage_mass: torch.Tensor,
        assignment_purity: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        n_cls, n_shot, n_view, n_stage, dim = support_stage_features.shape
        candidates = support_stage_features.reshape(n_cls, n_shot * n_view, n_stage, dim)
        weights = (stage_mass * assignment_purity).reshape(n_cls, n_shot * n_view, n_stage)
        weighted = torch.einsum("ncs,ncsd->nsd", weights, candidates)
        class_stage = F.normalize(weighted / weights.sum(dim=1).unsqueeze(-1).clamp_min(1e-6), dim=-1)
        return class_stage, weights

    def _evidence_components(
        self,
        support_stage_features: torch.Tensor,
        stage_mass: torch.Tensor,
        assignment_purity: torch.Tensor,
        class_stage_features: torch.Tensor,
        stage_text: torch.Tensor,
        candidate_weights: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        n_cls, n_shot, n_view, n_stage, dim = support_stage_features.shape
        candidates = support_stage_features.reshape(n_cls, n_shot * n_view, n_stage, dim)
        # Leave each candidate out of the center used to validate it.  A
        # candidate therefore cannot make its own stability look better.
        weighted_candidates = candidate_weights.unsqueeze(-1) * candidates
        total_weighted = weighted_candidates.sum(dim=1, keepdim=True)
        total_weight = candidate_weights.sum(dim=1, keepdim=True)
        excluding_weight = total_weight - candidate_weights
        excluding_sum = total_weighted - weighted_candidates
        loo_center = F.normalize(
            excluding_sum / excluding_weight.unsqueeze(-1).clamp_min(1e-6), dim=-1
        )
        stability_cos = (candidates * loo_center).sum(dim=-1)
        stability_unit = ((stability_cos + 1.0) * 0.5).clamp(0.0, 1.0)
        valid_candidate = (candidate_weights > 1e-6) & (excluding_weight > 1e-6)
        stability_weights = candidate_weights * valid_candidate.to(candidate_weights.dtype)
        stability = _safe_weighted_mean(stability_unit, stability_weights, dim=1)
        stability_available = stability_weights.sum(dim=1) > 1e-6
        stability = torch.where(stability_available, stability, torch.zeros_like(stability))
        coverage = stage_mass.mean(dim=(1, 2)).clamp(0.0, 1.0)
        confidence = assignment_purity.mean(dim=(1, 2)).clamp(0.0, 1.0)

        positive = torch.einsum("nsd,nsd->ns", class_stage_features.float(), stage_text.float())
        all_sim = torch.einsum("nsd,mld->nsml", class_stage_features.float(), stage_text.float())
        class_ids = torch.arange(n_cls, device=stage_text.device).view(n_cls, 1, 1, 1)
        stage_ids = torch.arange(n_stage, device=stage_text.device).view(1, n_stage, 1, 1)
        neg_class_ids = torch.arange(n_cls, device=stage_text.device).view(1, 1, n_cls, 1)
        neg_stage_ids = torch.arange(n_stage, device=stage_text.device).view(1, 1, 1, n_stage)
        self_mask = (class_ids == neg_class_ids) & (stage_ids == neg_stage_ids)
        negatives = all_sim.masked_fill(self_mask, float("-inf")).flatten(2)
        negative_score = self.margin_temperature * torch.logsumexp(
            negatives / self.margin_temperature, dim=-1
        )
        margin = positive - negative_score
        discriminativeness = torch.sigmoid(margin / self.margin_temperature)

        components = {
            "stability": stability,
            "stability_available": stability_available,
            "coverage": coverage,
            "confidence": confidence,
            "discriminativeness": discriminativeness,
            "positive_similarity": positive,
            "negative_score": negative_score,
            "discriminative_margin": margin,
        }
        for name, tensor in components.items():
            if tensor.dtype != torch.bool:
                _assert_finite(name, tensor)
        return components

    def _enabled_evidence_names(self) -> list[str]:
        enabled = []
        if self.use_stability:
            enabled.append("stability")
        if self.use_coverage:
            enabled.append("coverage")
        if self.use_confidence:
            enabled.append("confidence")
        if self.use_discriminativeness:
            enabled.append("discriminativeness")
        if not enabled:
            raise ValueError("EC-SASE requires at least one enabled evidence component")
        return enabled

    def _calibrate_stage_evidence(
        self, evidence_components: Dict[str, torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        all_names = ["stability", "coverage", "confidence", "discriminativeness"]
        enabled_names = self._enabled_evidence_names()
        component_stack = torch.stack(
            [evidence_components[name].clamp(0.0, 1.0) for name in enabled_names], dim=-1
        )
        enabled_indices = torch.tensor(
            [all_names.index(name) for name in enabled_names],
            device=self.evidence_weight_raw.device,
            dtype=torch.long,
        )
        positive_weights = F.softplus(
            self.evidence_weight_raw.index_select(0, enabled_indices)
        ).to(component_stack)
        evidence_logit = self.evidence_bias.to(component_stack) + torch.einsum(
            "nsj,j->ns", component_stack, positive_weights
        )
        stage_evidence = F.softplus(evidence_logit).clamp(max=20.0)
        posterior = self.dirichlet_prior + stage_evidence
        stage_weights = posterior / posterior.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        total_evidence = stage_evidence.sum(dim=-1)
        stage_certainty = total_evidence / (
            self.num_stages * self.dirichlet_prior + total_evidence
        ).clamp_min(1e-6)
        _assert_finite("stage evidence", stage_evidence)
        _assert_finite("stage weights", stage_weights)
        _assert_finite("stage certainty", stage_certainty)
        return stage_evidence, stage_weights, stage_certainty

    def forward(
        self,
        support_raw_view1: Optional[torch.Tensor] = None,
        support_raw_view2: Optional[torch.Tensor] = None,
        query_raw: Optional[torch.Tensor] = None,
        episode_class_ids: Optional[torch.Tensor] = None,
        support_proto: Optional[torch.Tensor] = None,
        query_features: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        if (
            isinstance(support_raw_view2, torch.Tensor)
            and support_raw_view2.ndim == 3
            and isinstance(query_raw, torch.Tensor)
            and query_raw.ndim == 1
            and episode_class_ids is None
        ):
            episode_class_ids = query_raw
            query_raw = support_raw_view2
            support_raw_view2 = None
        if support_raw_view1 is None:
            support_raw_view1 = support_proto
        if query_raw is None:
            query_raw = query_features
        if support_raw_view1 is None or query_raw is None or episode_class_ids is None:
            raise ValueError("support_raw_view1, query_raw, and episode_class_ids are required")
        if support_raw_view1.ndim == 3:
            support_raw_view1 = support_raw_view1.unsqueeze(1)
        if support_raw_view2 is None and self.use_stability:
            raise ValueError(
                "EC-SASE stability requires a genuinely sampled second support view."
            )
        if support_raw_view2 is not None:
            if support_raw_view2.ndim == 3:
                support_raw_view2 = support_raw_view2.unsqueeze(1)
            if support_raw_view1.shape != support_raw_view2.shape:
                raise ValueError("support_raw_view1 and support_raw_view2 must have the same shape")

        stage_text = self._select_stage_text(episode_class_ids, support_raw_view1.device)
        support_assignment_v1 = self._assign_support(support_raw_view1, stage_text)
        support_assignment_v2 = (
            self._assign_support(support_raw_view2, stage_text)
            if support_raw_view2 is not None
            else None
        )
        query_assignment = self._assign_query(query_raw, stage_text.to(device=query_raw.device))

        support_real_v1 = support_assignment_v1[..., : self.num_stages]
        query_real = query_assignment[..., : self.num_stages]
        feat_v1, mass_v1, purity_v1 = self._stage_representations(
            support_raw_view1, support_assignment_v1
        )
        features_by_view = [feat_v1]
        mass_by_view = [mass_v1]
        purity_by_view = [purity_v1]
        if support_raw_view2 is not None:
            feat_v2, mass_v2, purity_v2 = self._stage_representations(
                support_raw_view2, support_assignment_v2
            )
            features_by_view.append(feat_v2)
            mass_by_view.append(mass_v2)
            purity_by_view.append(purity_v2)
        support_stage_features = torch.stack(features_by_view, dim=2)
        stage_mass = torch.stack(mass_by_view, dim=2)
        assignment_purity = torch.stack(purity_by_view, dim=2)
        class_stage_features, candidate_weights = self._aggregate_class_stage_features(
            support_stage_features, stage_mass, assignment_purity
        )
        evidence_components = self._evidence_components(
            support_stage_features,
            stage_mass,
            assignment_purity,
            class_stage_features,
            stage_text,
            candidate_weights,
        )
        stage_evidence, stage_weights, stage_certainty = self._calibrate_stage_evidence(
            evidence_components
        )
        if not self.dynamic_reliability:
            stage_evidence = stage_evidence.new_zeros(stage_evidence.shape)
            stage_weights = torch.full_like(stage_weights, 1.0 / self.num_stages)
            stage_certainty = stage_certainty.new_zeros(stage_certainty.shape)
        query_stage_num = torch.einsum(
            "bnts,btd->bnsd", query_real.float(), F.normalize(query_raw.float(), dim=-1)
        )
        query_stage_den = query_real.float().sum(dim=2).unsqueeze(-1).clamp_min(1e-6)
        query_stage_feature = F.normalize(query_stage_num / query_stage_den, dim=-1)
        semantic_stage_scores = torch.einsum(
            "bnsd,nsd->bns", query_stage_feature, stage_text.float()
        )
        semantic_logits = self.semantic_scale * torch.einsum(
            "bns,ns->bn", semantic_stage_scores, stage_weights
        )
        _assert_finite("semantic logits", semantic_logits)
        stage_weight_entropy = -(
            stage_weights.clamp_min(1e-8) * stage_weights.clamp_min(1e-8).log()
        ).sum(dim=-1)
        diagnostics = {
            "support_null_probability_v1": support_assignment_v1[..., -1].detach().mean(),
            "support_null_probability_v2": (
                support_assignment_v2[..., -1].detach().mean()
                if support_assignment_v2 is not None
                else support_assignment_v1.new_zeros(())
            ),
            "query_null_probability": query_assignment[..., -1].detach().mean(),
            "stability_mean": evidence_components["stability"].detach().mean(dim=0),
            "coverage_mean": evidence_components["coverage"].detach().mean(dim=0),
            "confidence_mean": evidence_components["confidence"].detach().mean(dim=0),
            "discriminativeness_mean": evidence_components["discriminativeness"].detach().mean(dim=0),
            "stage_evidence_mean": stage_evidence.detach().mean(dim=0),
            "stage_certainty_mean": stage_certainty.detach().mean(),
            "stage_weights_mean": stage_weights.detach().mean(dim=0),
            "semantic_logit_mean": semantic_logits.detach().mean(),
            "semantic_logit_std": semantic_logits.detach().std(unbiased=False),
            "semantic_logit_min": semantic_logits.detach().min(),
            "semantic_logit_max": semantic_logits.detach().max(),
            "stage_weight_entropy_mean": stage_weight_entropy.detach().mean(),
            "stage_weight_min": stage_weights.detach().min(),
            "stage_weight_max": stage_weights.detach().max(),
            "stage_evidence_min": stage_evidence.detach().min(),
            "stage_evidence_max": stage_evidence.detach().max(),
            "stability_enabled": self.use_stability,
            "num_support_views": support_stage_features.shape[2],
        }
        return {
            "stage_text_features": stage_text,
            "null_text_anchor": self._null_anchor().to(device=support_raw_view1.device),
            "support_assignment_v1": support_assignment_v1,
            "support_assignment_v2": support_assignment_v2,
            "query_assignment": query_assignment,
            "support_stage_assignment": support_real_v1.mean(dim=1),
            "support_stage_assignment_by_shot": support_real_v1,
            "support_null_probability": support_assignment_v1[..., -1].squeeze(1)
            if support_assignment_v1.shape[1] == 1
            else support_assignment_v1[..., -1],
            "query_null_probability": query_assignment[..., -1],
            "query_stage_assignment": query_real,
            "support_stage_features": support_stage_features,
            "class_stage_features": class_stage_features,
            "stage_mass": stage_mass,
            "assignment_purity": assignment_purity,
            "candidate_weights": candidate_weights,
            "evidence_components": evidence_components,
            "stability": evidence_components["stability"],
            "coverage": evidence_components["coverage"],
            "confidence": evidence_components["confidence"],
            "discriminativeness": evidence_components["discriminativeness"],
            "stage_weights": stage_weights,
            "stage_certainty": stage_certainty,
            "stage_evidence": stage_evidence,
            "semantic_logits": semantic_logits,
            "query_stage_features": query_stage_feature,
            "semantic_summary": F.normalize(torch.einsum("ns,nsd->nd", stage_weights, class_stage_features), dim=-1),
            "diagnostics": diagnostics,
            "auxiliary_losses": {},
        }
