"""Shot-wise visual distances and OTAM wrappers.

The functions here do not alter the original OTAM dynamic program.  They only
reshape per-shot distance matrices into the 4D format expected by the existing
OTAM function and average the resulting shot distances over K.
"""

from __future__ import annotations

from typing import Callable, Dict, Optional

import torch
import torch.nn.functional as F


VALID_EC_SATM_MODES = {"analysis_only", "semantic_only", "matching_only", "full"}


def select_ec_satm_logits(
    mode: str,
    base_otam_logits: torch.Tensor,
    modulated_visual_logits: Optional[torch.Tensor] = None,
    semantic_logits: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Define the corrected inference meaning of every EC-SATM mode."""
    mode = str(mode).lower()
    if mode not in VALID_EC_SATM_MODES:
        raise ValueError(f"Unsupported EC_SATM_MODE: {mode}")
    if mode == "semantic_only":
        if semantic_logits is None:
            raise ValueError("semantic_only requires semantic_logits")
        return semantic_logits
    if mode in {"matching_only", "full"}:
        if modulated_visual_logits is None:
            raise ValueError(f"{mode} requires modulated_visual_logits")
        return modulated_visual_logits
    return base_otam_logits


def shotwise_frame_distance(
    query_matching: torch.Tensor,
    support_matching: torch.Tensor,
) -> torch.Tensor:
    """Compute [Bq,N,K,T,T] cosine distance from matching features."""

    if query_matching.ndim != 3:
        raise ValueError("query_matching must have shape [Bq,T,d]")
    if support_matching.ndim != 4:
        raise ValueError("support_matching must have shape [N,K,T,d]")
    if query_matching.shape[-1] != support_matching.shape[-1]:
        raise ValueError("query/support matching feature dimensions must agree")
    if query_matching.shape[1] != support_matching.shape[2]:
        raise ValueError("query/support temporal lengths must agree for clean OTAM")
    query_norm = F.normalize(query_matching.float(), dim=-1)
    support_norm = F.normalize(support_matching.float(), dim=-1)
    similarity = torch.einsum("bid,nkjd->bnkij", query_norm, support_norm)
    distance = 1.0 - similarity
    if not torch.isfinite(distance).all():
        raise FloatingPointError("shotwise_frame_distance produced non-finite values")
    return distance.to(dtype=query_matching.dtype)


def shotwise_bidirectional_otam(
    distance: torch.Tensor,
    otam_fn: Callable[[torch.Tensor], torch.Tensor],
) -> Dict[str, torch.Tensor]:
    """Run original bidirectional OTAM for each shot and average over K."""

    if distance.ndim != 5:
        raise ValueError("distance must have shape [Bq,N,K,T,T]")
    bsz, num_classes, num_shots, q_time, s_time = distance.shape
    flat = distance.reshape(bsz, num_classes * num_shots, q_time, s_time)
    forward = otam_fn(flat)
    backward = otam_fn(flat.transpose(-1, -2))
    shot_distance = (forward + backward).reshape(bsz, num_classes, num_shots)
    class_distance = shot_distance.mean(dim=-1)
    logits = -class_distance
    for name, tensor in (
        ("shot_distance", shot_distance),
        ("class_distance", class_distance),
        ("logits", logits),
    ):
        if not torch.isfinite(tensor).all():
            raise FloatingPointError(f"shotwise_bidirectional_otam produced non-finite {name}")
    return {
        "logits": logits,
        "shot_distance": shot_distance,
        "class_distance": class_distance,
        "forward_distance": forward.reshape(bsz, num_classes, num_shots),
        "backward_distance": backward.reshape(bsz, num_classes, num_shots),
    }


def shotwise_otam_logits(
    query_matching: torch.Tensor,
    support_matching: torch.Tensor,
    otam_fn: Callable[[torch.Tensor], torch.Tensor],
) -> Dict[str, torch.Tensor]:
    base_distance = shotwise_frame_distance(query_matching, support_matching)
    output = shotwise_bidirectional_otam(base_distance, otam_fn)
    output["base_distance"] = base_distance
    return output
