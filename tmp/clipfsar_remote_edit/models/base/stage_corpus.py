"""Stage text loading and frozen CLIP text-bank construction for EC-SASE."""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml


DEFAULT_NUM_STAGES = 3
DEFAULT_NULL_PROMPTS = (
    "A video segment showing background or transition frames unrelated to a clear action stage.",
    "A video segment where the action stage is unclear, occluded, or not visually explained.",
    "A video segment showing motion between ordered action stages rather than a named sub-action.",
)


def normalize_class_name(name: str) -> str:
    return " ".join(str(name).replace("_", " ").strip().lower().split())


def normalize_dataset_name(name: str) -> str:
    return str(name).strip().lower().replace("-", "_")


def resolve_normalized_corpus_path(
    corpus_root_or_file: Union[str, Path],
    dataset_name: Optional[str] = None,
) -> Path:
    """Resolve ``corpus/normalized/{dataset}_ordered_stages.yml`` or a direct file."""

    path = Path(corpus_root_or_file).expanduser()
    if path.is_file():
        return path
    if dataset_name is None:
        raise ValueError("dataset_name is required when corpus path is a directory")
    dataset_key = normalize_dataset_name(dataset_name)
    return path / "normalized" / f"{dataset_key}_ordered_stages.yml"


def _extract_stage_list(entry) -> List[str]:
    if isinstance(entry, dict):
        for key in ("ordered_stages", "stages", "descriptions", "sub_act_en_li"):
            if key in entry:
                entry = entry[key]
                break
        else:
            return []
    if not isinstance(entry, (list, tuple)):
        return []
    return [str(item).strip() for item in entry if str(item).strip()]


def load_normalized_stage_descriptions(
    corpus_root_or_file: Union[str, Path],
    dataset_name: Optional[str],
    class_names: Iterable[str],
    num_stages: int = DEFAULT_NUM_STAGES,
) -> List[List[str]]:
    """Load class-aligned ordered-stage descriptions with no fallback or reduction."""

    if int(num_stages) != DEFAULT_NUM_STAGES:
        raise ValueError("EC-SASE normalized corpus currently requires exactly S=3 stages")
    path = resolve_normalized_corpus_path(corpus_root_or_file, dataset_name)
    if not path.is_file():
        raise FileNotFoundError(f"Normalized stage corpus not found: {path}")
    with path.open("r", encoding="utf-8") as handle:
        raw_corpus = yaml.safe_load(handle) or {}
    if not isinstance(raw_corpus, dict):
        raise ValueError(f"Normalized stage corpus must be a mapping: {path}")
    corpus = {normalize_class_name(key): value for key, value in raw_corpus.items()}

    aligned: List[List[str]] = []
    missing: List[str] = []
    wrong_length: Dict[str, int] = {}
    for raw_name in class_names:
        class_name = normalize_class_name(raw_name)
        descriptions = _extract_stage_list(corpus.get(class_name))
        if not descriptions:
            missing.append(class_name)
            continue
        if len(descriptions) != num_stages:
            wrong_length[class_name] = len(descriptions)
            continue
        aligned.append(descriptions)

    if missing or wrong_length:
        details = []
        if missing:
            details.append(f"missing={missing}")
        if wrong_length:
            details.append(f"wrong_length={wrong_length}")
        raise ValueError(
            f"Invalid normalized stage corpus {path}; every requested class must have "
            f"exactly {num_stages} descriptions ({'; '.join(details)})"
        )
    return aligned


def build_stage_prompts(
    class_names: Sequence[str],
    stage_descriptions: Sequence[Sequence[str]],
    prompt_mode: str = "ordered_stage",
    stage_names: Optional[Sequence[str]] = None,
) -> List[List[str]]:
    """Build the fixed EC-SASE prompt template for ordered stages."""

    if len(class_names) != len(stage_descriptions):
        raise ValueError("class_names and stage_descriptions must have the same length")
    if prompt_mode not in {"ordered_stage", "position_aware", "static"}:
        raise ValueError("prompt_mode must be ordered_stage, position_aware, or static")
    if prompt_mode == "static":
        raise ValueError("EC-SASE no longer supports static stage prompts in the corrected route")

    prompts: List[List[str]] = []
    for raw_name, descriptions in zip(class_names, stage_descriptions):
        if len(descriptions) != DEFAULT_NUM_STAGES:
            raise ValueError("Each class must provide exactly three stage descriptions")
        class_name = normalize_class_name(raw_name)
        class_prompts = []
        for stage_index, description in enumerate(descriptions):
            class_prompts.append(
                f'A video showing ordered stage {stage_index + 1} of the action '
                f'"{class_name}": {description}'
            )
        prompts.append(class_prompts)
    return prompts


# Backward-compatible name used by older tests/imports; the corrected route is strict.
def load_stage_descriptions(
    corpus_path: str,
    class_names: Iterable[str],
    num_stages: int = DEFAULT_NUM_STAGES,
    allow_fallback: bool = False,
) -> Tuple[List[List[str]], Dict[str, List[str]]]:
    if allow_fallback:
        raise ValueError("Fallback stage descriptions are disabled for the corrected EC-SASE route")
    descriptions = load_normalized_stage_descriptions(
        corpus_path, None, class_names, num_stages=num_stages
    )
    return descriptions, {"fallback": [], "reduced": []}


class StageTextBank(nn.Module):
    """Frozen stage and null CLIP text anchors stored as module buffers."""

    def __init__(
        self,
        stage_text_anchors: torch.Tensor,
        null_text_anchor: torch.Tensor,
        class_names: Sequence[str],
        stage_prompts: Sequence[Sequence[str]],
        null_prompts: Sequence[str] = DEFAULT_NULL_PROMPTS,
    ) -> None:
        super().__init__()
        if stage_text_anchors.ndim != 3:
            raise ValueError(
                f"stage_text_anchors must have shape [num_classes,S,d], got {tuple(stage_text_anchors.shape)}"
            )
        if stage_text_anchors.shape[1] != DEFAULT_NUM_STAGES:
            raise ValueError("stage_text_anchors must use S=3 ordered stages")
        if null_text_anchor.ndim != 1:
            raise ValueError(f"null_text_anchor must have shape [d], got {tuple(null_text_anchor.shape)}")
        if stage_text_anchors.shape[-1] != null_text_anchor.shape[-1]:
            raise ValueError("stage and null text anchor dimensions must match")
        if len(class_names) != stage_text_anchors.shape[0]:
            raise ValueError("class_names length must match stage_text_anchors")
        if len(stage_prompts) != len(class_names):
            raise ValueError("stage_prompts length must match class_names")
        if not torch.isfinite(stage_text_anchors).all() or not torch.isfinite(null_text_anchor).all():
            raise ValueError("StageTextBank received non-finite anchors")

        self.class_names = [normalize_class_name(name) for name in class_names]
        self.stage_prompts = [list(prompts) for prompts in stage_prompts]
        self.null_prompts = list(null_prompts)
        self.num_stages = DEFAULT_NUM_STAGES
        self.dim = int(stage_text_anchors.shape[-1])
        self.register_buffer(
            "stage_text_anchors", F.normalize(stage_text_anchors.float(), dim=-1), persistent=True
        )
        self.register_buffer(
            "null_text_anchor", F.normalize(null_text_anchor.float(), dim=-1), persistent=True
        )

    def episode_stage_text(self, episode_class_ids: torch.Tensor) -> torch.Tensor:
        return self.stage_text_anchors[episode_class_ids.long()]


def build_stage_text_bank(
    corpus_root_or_file: Union[str, Path],
    dataset_name: Optional[str],
    class_names: Sequence[str],
    clip_model: nn.Module,
    tokenize_fn: Callable[[Union[str, List[str]]], torch.Tensor],
    num_stages: int = DEFAULT_NUM_STAGES,
    null_prompts: Sequence[str] = DEFAULT_NULL_PROMPTS,
    device: Optional[torch.device] = None,
) -> StageTextBank:
    descriptions = load_normalized_stage_descriptions(
        corpus_root_or_file, dataset_name, class_names, num_stages=num_stages
    )
    stage_prompts = build_stage_prompts(class_names, descriptions)
    flat_stage_prompts = [prompt for class_prompts in stage_prompts for prompt in class_prompts]
    all_prompts = flat_stage_prompts + list(null_prompts)
    if device is None:
        try:
            device = next(clip_model.parameters()).device
        except StopIteration:
            device = torch.device("cpu")
    with torch.no_grad():
        text_tokens = tokenize_fn(all_prompts).to(device=device)
        text_features = clip_model.encode_text(text_tokens).detach().float()
    stage_count = len(flat_stage_prompts)
    stage_text = text_features[:stage_count].reshape(len(class_names), num_stages, -1)
    null_text = text_features[stage_count:].mean(dim=0)
    return StageTextBank(
        stage_text_anchors=stage_text,
        null_text_anchor=null_text,
        class_names=class_names,
        stage_prompts=stage_prompts,
        null_prompts=null_prompts,
    )
