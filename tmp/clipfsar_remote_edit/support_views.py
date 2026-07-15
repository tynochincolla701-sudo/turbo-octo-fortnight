"""Dual support-view temporal sampling helpers.

These helpers are intentionally independent from video decoding so they can be
unit-tested without a dataset mount.  The episode dataset uses them to produce
two support views while keeping its legacy flattened ``support_set`` output.
"""

from dataclasses import dataclass
import random
from typing import Any, Dict, Optional

import torch


@dataclass(frozen=True)
class SupportViewSample:
    indices: torch.Tensor
    view_id: int
    split: str
    fallback_spatial: bool
    fallback_reason: str

    def to_metadata(self) -> Dict[str, Any]:
        return {
            "view_id": int(self.view_id),
            "split": self.split,
            "temporal_indices": [int(v) for v in self.indices.tolist()],
            "fallback_spatial": bool(self.fallback_spatial),
            "fallback_reason": self.fallback_reason,
        }


def _as_positive_int(name: str, value: int) -> int:
    value = int(value)
    if value <= 0:
        raise ValueError(f"{name} must be positive, got {value}")
    return value


def _clip_indices(values: torch.Tensor, vid_length: int) -> torch.Tensor:
    return torch.round(torch.clamp(values, 0, vid_length - 1)).long()


def _interval_clip_length(
    vid_length: int,
    vid_fps: float,
    num_frames: int,
    sampling_rate: int,
    target_fps: float,
) -> float:
    if num_frames == 1:
        return 1.0
    if sampling_rate > 40:
        interval = max(vid_length // num_frames, 1)
        return float(min(vid_length, interval * num_frames))
    effective_fps = float(target_fps) if target_fps and target_fps > 0 else max(float(vid_fps), 1.0)
    clip_length = float(num_frames) * float(sampling_rate) * max(float(vid_fps), 1.0) / effective_fps
    if clip_length > vid_length:
        interval = max(vid_length // num_frames, 1)
        clip_length = float(min(vid_length, interval * num_frames))
    return max(1.0, min(float(vid_length), clip_length))


def _sample_interval_indices(
    vid_length: int,
    vid_fps: float,
    num_frames: int,
    sampling_rate: int,
    target_fps: float,
    split: str,
    view_id: int,
    rng: Optional[random.Random],
) -> torch.Tensor:
    if num_frames == 1:
        if split == "train":
            generator = rng if rng is not None else random
            return torch.tensor([generator.randint(0, vid_length - 1)], dtype=torch.long)
        fraction = 0.25 if view_id % 2 == 0 else 0.75
        return torch.tensor([int(round((vid_length - 1) * fraction))], dtype=torch.long)

    clip_length = _interval_clip_length(vid_length, vid_fps, num_frames, sampling_rate, target_fps)
    max_start = max(float(vid_length) - clip_length, 0.0)
    if split == "train":
        generator = rng if rng is not None else random
        start = generator.uniform(0.0, max_start)
    else:
        fraction = 0.25 if view_id % 2 == 0 else 0.75
        start = max_start * fraction
    interval = 1.0 if num_frames <= 1 else max((clip_length - 1.0) / float(num_frames - 1), 0.0)
    end = start + interval * float(num_frames - 1)
    return _clip_indices(torch.linspace(start, end, num_frames), vid_length)


def _sample_segment_indices(
    vid_length: int,
    num_frames: int,
    split: str,
    view_id: int,
    rng: Optional[random.Random],
) -> torch.Tensor:
    edges = torch.linspace(0, vid_length, num_frames + 1)
    values = []
    generator = rng if rng is not None else random
    for idx in range(num_frames):
        left = float(edges[idx].item())
        right = float(edges[idx + 1].item())
        if split == "train":
            fraction = generator.random()
        else:
            fraction = 0.33 if view_id % 2 == 0 else 0.67
        values.append(left + (right - left) * fraction)
    return _clip_indices(torch.tensor(values), vid_length)


def sample_support_view_indices(
    vid_length: int,
    vid_fps: float,
    num_frames: int,
    sampling_mode: str,
    sampling_rate: int,
    target_fps: float,
    split: str,
    view_id: int,
    rng: Optional[random.Random] = None,
) -> SupportViewSample:
    """Return temporal indices and fallback metadata for one support view."""

    vid_length = _as_positive_int("vid_length", vid_length)
    num_frames = _as_positive_int("num_frames", num_frames)
    view_id = int(view_id)
    split = str(split)
    if sampling_mode == "interval_based":
        indices = _sample_interval_indices(
            vid_length, vid_fps, num_frames, sampling_rate, target_fps, split, view_id, rng
        )
    elif sampling_mode == "segment_based":
        indices = _sample_segment_indices(vid_length, num_frames, split, view_id, rng)
    else:
        raise ValueError(f"Unsupported sampling_mode: {sampling_mode}")

    unique_count = int(torch.unique(indices).numel())
    needs_fallback = vid_length <= num_frames or unique_count < min(num_frames, vid_length)
    reason = "short_video_spatial_crop" if needs_fallback else ""
    return SupportViewSample(indices, view_id, split, needs_fallback, reason)


def flatten_support_view_batch(video_batch: torch.Tensor) -> torch.Tensor:
    """Convert [num_videos,T,C,H,W] support views to legacy [num_videos*T,C,H,W]."""

    if not isinstance(video_batch, torch.Tensor):
        raise TypeError("video_batch must be a torch.Tensor")
    if video_batch.ndim != 5:
        raise ValueError(f"video_batch must have shape [B,T,C,H,W], got {tuple(video_batch.shape)}")
    if not torch.isfinite(video_batch).all():
        raise ValueError("video_batch contains non-finite values")
    bsz, num_frames, channels, height, width = video_batch.shape
    return video_batch.reshape(bsz * num_frames, channels, height, width)
