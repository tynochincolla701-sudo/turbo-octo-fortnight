"""Explicit raw/matching feature containers for the EC-SATM pipeline.

The raw stream is the visual encoder output before any class-text or temporal
matching transformation.  The matching stream is the feature representation
that is allowed to enter OTAM.  Keeping both streams in one immutable-looking
container makes accidental reuse of matching features for EC-SASE easier to
detect in review and tests.
"""

from dataclasses import dataclass
from typing import Optional

import torch


def _assert_video_features(name: str, value: torch.Tensor) -> None:
    if not isinstance(value, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor")
    if value.ndim != 3:
        raise ValueError(f"{name} must have shape [batch,time,dim], got {tuple(value.shape)}")
    if not torch.isfinite(value).all():
        raise ValueError(f"{name} contains non-finite values")


@dataclass
class FeatureViews:
    """Raw visual and OTAM matching features for one support/query episode."""

    support_raw: torch.Tensor
    query_raw: torch.Tensor
    support_matching: torch.Tensor
    query_matching: torch.Tensor

    def validate(self) -> "FeatureViews":
        for name in ("support_raw", "query_raw", "support_matching", "query_matching"):
            _assert_video_features(name, getattr(self, name))
        if self.support_raw.shape != self.support_matching.shape:
            raise ValueError("support raw/matching feature shapes must agree")
        if self.query_raw.shape != self.query_matching.shape:
            raise ValueError("query raw/matching feature shapes must agree")
        if self.support_raw.shape[-1] != self.query_raw.shape[-1]:
            raise ValueError("support/query feature dimensions must agree")
        return self


def make_feature_views(
    support_raw: torch.Tensor,
    query_raw: torch.Tensor,
    support_matching: Optional[torch.Tensor] = None,
    query_matching: Optional[torch.Tensor] = None,
) -> FeatureViews:
    """Build and validate the two-stream feature interface.

    Frozen CLIP-OTAM uses the raw tensors for both streams.  Official
    CLIP-FSAR can pass its transformed tensors through ``*_matching`` while
    retaining the untouched raw tensors for EC-SASE.
    """

    views = FeatureViews(
        support_raw=support_raw,
        query_raw=query_raw,
        support_matching=support_raw if support_matching is None else support_matching,
        query_matching=query_raw if query_matching is None else query_matching,
    )
    return views.validate()
