import sys
import tempfile
import unittest
from pathlib import Path
import random

import torch
import torch.nn.functional as F
import yaml


ROOT_DIR = Path(__file__).resolve().parents[1]
BASE_DIR = Path(__file__).resolve().parents[1] / "models" / "base"
sys.path.insert(0, str(ROOT_DIR))
sys.path.insert(0, str(BASE_DIR))

from ec_mm import ECMM  # noqa: E402
from ec_sase import ECSASE  # noqa: E402
from feature_views import FeatureViews, make_feature_views  # noqa: E402
from stage_corpus import (  # noqa: E402
    DEFAULT_NULL_PROMPTS,
    StageTextBank,
    build_stage_prompts,
    build_stage_text_bank,
    load_normalized_stage_descriptions,
    load_stage_descriptions,
)
from shotwise_otam import (  # noqa: E402
    select_ec_satm_logits,
    shotwise_bidirectional_otam,
    shotwise_frame_distance,
    shotwise_otam_logits,
)
from support_views import flatten_support_view_batch, sample_support_view_indices  # noqa: E402
from tools.audit_stage_corpus import audit  # noqa: E402


class FeatureViewsTest(unittest.TestCase):
    def test_frozen_baseline_uses_raw_for_matching(self):
        support = torch.randn(2, 8, 16)
        query = torch.randn(3, 8, 16)
        views = make_feature_views(support, query)
        self.assertIs(views.support_raw, views.support_matching)
        self.assertIs(views.query_raw, views.query_matching)
        self.assertEqual(views.validate(), views)

    def test_official_matching_stream_is_separate_from_raw(self):
        support = torch.randn(2, 8, 16)
        query = torch.randn(3, 8, 16)
        support_matching = support + 0.1
        query_matching = query - 0.1
        views = make_feature_views(support, query, support_matching, query_matching)
        self.assertIsNot(views.support_raw, views.support_matching)
        self.assertIsNot(views.query_raw, views.query_matching)
        torch.testing.assert_close(views.support_raw, support)
        torch.testing.assert_close(views.query_matching, query_matching)

    def test_feature_views_reject_nonfinite_or_wrong_shape(self):
        with self.assertRaises(ValueError):
            make_feature_views(torch.randn(2, 16), torch.randn(3, 8, 16))
        bad = torch.randn(2, 8, 16)
        bad[0, 0, 0] = float("nan")
        with self.assertRaises(ValueError):
            make_feature_views(bad, torch.randn(3, 8, 16))


class SupportViewsTest(unittest.TestCase):
    def test_eval_support_views_use_different_deterministic_offsets(self):
        view1 = sample_support_view_indices(
            vid_length=96,
            vid_fps=30.0,
            num_frames=8,
            sampling_mode="interval_based",
            sampling_rate=2,
            target_fps=30.0,
            split="test",
            view_id=0,
        )
        view2 = sample_support_view_indices(
            vid_length=96,
            vid_fps=30.0,
            num_frames=8,
            sampling_mode="interval_based",
            sampling_rate=2,
            target_fps=30.0,
            split="test",
            view_id=1,
        )
        self.assertFalse(view1.fallback_spatial)
        self.assertFalse(view2.fallback_spatial)
        self.assertFalse(torch.equal(view1.indices, view2.indices))
        self.assertEqual(view1.to_metadata()["view_id"], 0)

    def test_train_support_views_can_be_independently_sampled(self):
        view1 = sample_support_view_indices(
            96, 30.0, 8, "segment_based", 2, 30.0, "train", 0, rng=random.Random(1)
        )
        view2 = sample_support_view_indices(
            96, 30.0, 8, "segment_based", 2, 30.0, "train", 1, rng=random.Random(2)
        )
        self.assertFalse(torch.equal(view1.indices, view2.indices))
        self.assertEqual(view1.indices.shape, (8,))

    def test_short_video_records_spatial_fallback(self):
        view = sample_support_view_indices(
            4, 30.0, 8, "segment_based", 2, 30.0, "test", 1
        )
        self.assertTrue(view.fallback_spatial)
        self.assertEqual(view.fallback_reason, "short_video_spatial_crop")
        self.assertTrue(torch.all((view.indices >= 0) & (view.indices < 4)))

    def test_flatten_support_view_batch_matches_legacy_shape(self):
        support_view = torch.randn(5, 8, 3, 4, 4)
        flat = flatten_support_view_batch(support_view)
        self.assertEqual(flat.shape, (40, 3, 4, 4))
        torch.testing.assert_close(flat[8], support_view[1, 0])
        with self.assertRaises(ValueError):
            flatten_support_view_batch(torch.randn(5, 3, 4, 4))


class StageCorpusTest(unittest.TestCase):
    def test_loads_normalized_yaml_in_class_order(self):
        content = """
drink:
  sub_act_en_li:
    - pick up the container
    - bring it to the mouth
    - drink from it
brush_hair:
  sub_act_en_li:
    - pick up a brush
    - brush the hair
    - lower the brush
"""
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "normalized" / "hmdb51_ordered_stages.yml"
            path.parent.mkdir()
            path.write_text(content, encoding="utf-8")
            descriptions = load_normalized_stage_descriptions(
                directory, "hmdb51", ["brush hair", "drink"], num_stages=3
            )
        self.assertEqual(descriptions[0][0], "pick up a brush")
        prompts = build_stage_prompts(
            ["brush hair", "drink"], descriptions
        )
        self.assertEqual(
            prompts[0][0],
            'A video showing ordered stage 1 of the action "brush hair": pick up a brush',
        )
        self.assertIn("ordered stage 3", prompts[1][2])

    def test_normalized_yaml_rejects_missing_or_non_three_stage_entries(self):
        content = """
drink:
  - pick up the container
  - drink from it
"""
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "normalized" / "hmdb51_ordered_stages.yml"
            path.parent.mkdir()
            path.write_text(content, encoding="utf-8")
            with self.assertRaises(ValueError):
                load_normalized_stage_descriptions(directory, "hmdb51", ["drink"], num_stages=3)
            with self.assertRaises(ValueError):
                load_normalized_stage_descriptions(directory, "hmdb51", ["brush hair"], num_stages=3)

    def test_stage_text_bank_encodes_stage_and_null_anchors(self):
        class FakeClip(torch.nn.Module):
            def __init__(self, dim):
                super().__init__()
                self.dummy = torch.nn.Parameter(torch.zeros(1))
                self.dim = dim

            def encode_text(self, tokens):
                base = tokens.float().sum(dim=1, keepdim=True)
                offsets = torch.arange(self.dim, dtype=torch.float32, device=tokens.device).view(1, -1)
                return base + offsets + 1.0

        def fake_tokenize(texts):
            return torch.tensor(
                [[len(text), index + 1, len(text) % 7, 3] for index, text in enumerate(texts)],
                dtype=torch.long,
            )

        content = """
drink:
  - pick up the container
  - bring it to the mouth
  - drink from it
brush_hair:
  - pick up a brush
  - brush the hair
  - lower the brush
"""
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "normalized" / "hmdb51_ordered_stages.yml"
            path.parent.mkdir()
            path.write_text(content, encoding="utf-8")
            bank = build_stage_text_bank(
                directory,
                "hmdb51",
                ["brush hair", "drink"],
                FakeClip(dim=5),
                fake_tokenize,
            )
        self.assertIsInstance(bank, StageTextBank)
        self.assertEqual(bank.stage_text_anchors.shape, (2, 3, 5))
        self.assertEqual(bank.null_text_anchor.shape, (5,))
        self.assertEqual(len(bank.null_prompts), len(DEFAULT_NULL_PROMPTS))
        torch.testing.assert_close(
            bank.stage_text_anchors.norm(dim=-1), torch.ones(2, 3), atol=1e-6, rtol=0
        )
        torch.testing.assert_close(bank.null_text_anchor.norm(), torch.tensor(1.0), atol=1e-6, rtol=0)

    def test_hmdb51_audit_is_read_only_and_covers_all_classes(self):
        corpus = ROOT_DIR / "corpus" / "normalized" / "hmdb51_ordered_stages.yml"
        before = corpus.read_bytes()
        rows = audit(corpus)
        self.assertEqual(len(rows), 51)
        self.assertEqual(before, corpus.read_bytes())
        self.assertTrue(any(row["possible_semantic_error"] for row in rows))


class ECSASETest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.dim = 32
        self.train_bank = torch.randn(8, 3, self.dim)
        self.test_bank = torch.randn(4, 3, self.dim)
        self.support = torch.randn(5, 8, self.dim)
        self.support_shots = torch.randn(5, 2, 8, self.dim)
        self.query = torch.randn(6, 8, self.dim)
        self.class_ids = torch.arange(5)

    def test_static_hard_assignment_is_uniform(self):
        module = ECSASE(
            self.train_bank,
            self.test_bank,
            dim=self.dim,
            assignment_mode="hard",
            dynamic_reliability=False,
            use_stability=False,
            adapter_enabled=False,
        )
        output = module(
            support_raw_view1=self.support,
            query_raw=self.query,
            episode_class_ids=self.class_ids,
        )
        self.assertEqual(output["semantic_logits"].shape, (6, 5))
        self.assertEqual(output["support_stage_assignment"].shape, (5, 8, 3))
        self.assertEqual(output["support_null_probability"].shape, (5, 8))
        expected = torch.full((5, 3), 1.0 / 3.0)
        torch.testing.assert_close(output["stage_weights"], expected)

    def test_soft_episode_conditioned_output_contract(self):
        module = ECSASE(
            self.train_bank,
            self.test_bank,
            dim=self.dim,
            assignment_mode="soft",
            projection_dim=16,
            dynamic_reliability=True,
            use_coverage=True,
            use_discriminativeness=True,
            adapter_enabled=True,
            adapter_dropout=0.0,
        )
        output = module(
            support_raw_view1=self.support_shots,
            support_raw_view2=self.support_shots.flip(dims=[2]),
            query_raw=self.query,
            episode_class_ids=self.class_ids,
        )
        self.assertEqual(output["support_assignment_v1"].shape, (5, 2, 8, 4))
        self.assertEqual(output["support_assignment_v2"].shape, (5, 2, 8, 4))
        self.assertEqual(output["query_assignment"].shape, (6, 5, 8, 4))
        self.assertEqual(output["query_stage_assignment"].shape, (6, 5, 8, 3))
        self.assertEqual(output["support_stage_assignment_by_shot"].shape, (5, 2, 8, 3))
        self.assertEqual(output["support_stage_assignment"].shape, (5, 8, 3))
        self.assertEqual(output["support_stage_features"].shape, (5, 2, 2, 3, self.dim))
        self.assertEqual(output["stage_mass"].shape, (5, 2, 2, 3))
        self.assertEqual(output["assignment_purity"].shape, (5, 2, 2, 3))
        self.assertEqual(output["class_stage_features"].shape, (5, 3, self.dim))
        self.assertEqual(output["stability"].shape, (5, 3))
        self.assertEqual(output["coverage"].shape, (5, 3))
        self.assertEqual(output["confidence"].shape, (5, 3))
        self.assertEqual(output["discriminativeness"].shape, (5, 3))
        self.assertEqual(output["stage_evidence"].shape, (5, 3))
        self.assertEqual(output["stage_weights"].shape, (5, 3))
        self.assertEqual(output["stage_certainty"].shape, (5,))
        self.assertEqual(output["query_null_probability"].shape, (6, 5, 8))
        torch.testing.assert_close(
            output["support_assignment_v1"].sum(dim=-1),
            torch.ones(5, 2, 8),
            atol=1e-6,
            rtol=0,
        )
        torch.testing.assert_close(
            output["query_assignment"].sum(dim=-1),
            torch.ones(6, 5, 8),
            atol=1e-6,
            rtol=0,
        )
        self.assertEqual(output["semantic_summary"].shape, (5, self.dim))
        torch.testing.assert_close(
            output["stage_weights"].sum(dim=-1), torch.ones(5), atol=1e-6, rtol=0
        )
        self.assertTrue(torch.all(output["stage_weights"] >= 0))
        self.assertTrue(torch.all((output["stage_certainty"] >= 0) & (output["stage_certainty"] <= 1)))
        self.assertTrue(torch.all((output["stage_evidence"] >= 0) & (output["stage_evidence"] <= 20)))
        self.assertTrue(torch.isfinite(output["semantic_logits"]).all())

    def test_monotonic_calibrator_and_dirichlet_shrinkage(self):
        module = ECSASE(
            self.train_bank,
            self.test_bank,
            dim=self.dim,
        )
        low = {
            "stability": torch.zeros(2, 3),
            "coverage": torch.zeros(2, 3),
            "confidence": torch.zeros(2, 3),
            "discriminativeness": torch.zeros(2, 3),
        }
        high = {name: torch.ones(2, 3) for name in low}
        low_evidence, low_weights, low_certainty = module._calibrate_stage_evidence(low)
        high_evidence, high_weights, high_certainty = module._calibrate_stage_evidence(high)
        self.assertTrue(torch.all(high_evidence >= low_evidence))
        self.assertTrue(torch.all(high_certainty >= low_certainty))
        torch.testing.assert_close(low_weights.sum(dim=-1), torch.ones(2), atol=1e-6, rtol=0)
        torch.testing.assert_close(high_weights.sum(dim=-1), torch.ones(2), atol=1e-6, rtol=0)

    def test_identical_support_views_are_at_least_as_stable_as_random_views(self):
        module = ECSASE(
            self.train_bank,
            self.test_bank,
            dim=self.dim,
            null_text_train=torch.randn(self.dim),
            null_text_test=torch.randn(self.dim),
        )
        same = module(
            support_raw_view1=self.support_shots,
            support_raw_view2=self.support_shots.clone(),
            query_raw=self.query,
            episode_class_ids=self.class_ids,
        )
        random_view = module(
            support_raw_view1=self.support_shots,
            support_raw_view2=torch.randn_like(self.support_shots),
            query_raw=self.query,
            episode_class_ids=self.class_ids,
        )
        self.assertGreaterEqual(
            same["stability"].mean().item() + 1e-6,
            random_view["stability"].mean().item(),
        )

    def test_forward_assignments_do_not_require_query_labels(self):
        module = ECSASE(
            self.train_bank,
            self.test_bank,
            dim=self.dim,
            null_text_train=torch.randn(self.dim),
            null_text_test=torch.randn(self.dim),
        )
        output = module(
            support_raw_view1=self.support_shots,
            support_raw_view2=self.support_shots.flip(dims=[2]),
            query_raw=self.query,
            episode_class_ids=self.class_ids,
        )
        self.assertEqual(output["support_assignment_v1"].shape[-1], 4)
        self.assertEqual(output["query_assignment"].shape[:2], (6, 5))

    def test_stability_requires_real_view2_and_can_be_disabled(self):
        strict = ECSASE(self.train_bank, self.test_bank, dim=self.dim, use_stability=True)
        with self.assertRaisesRegex(ValueError, "genuinely sampled second support view"):
            strict(
                support_raw_view1=self.support_shots,
                query_raw=self.query,
                episode_class_ids=self.class_ids,
            )
        single = ECSASE(self.train_bank, self.test_bank, dim=self.dim, use_stability=False)
        output = single(
            support_raw_view1=self.support_shots,
            query_raw=self.query,
            episode_class_ids=self.class_ids,
        )
        self.assertIsNone(output["support_assignment_v2"])
        self.assertEqual(output["support_stage_features"].shape[2], 1)

    def test_leave_one_out_stability_matches_direct_two_view_cosine(self):
        module = ECSASE(self.train_bank, self.test_bank, dim=self.dim)
        first = F.normalize(torch.randn(1, 1, 3, self.dim), dim=-1)
        second = F.normalize(torch.randn(1, 1, 3, self.dim), dim=-1)
        features = torch.stack([first, second], dim=2)
        mass = torch.ones(1, 1, 2, 3)
        purity = torch.ones_like(mass)
        class_features, weights = module._aggregate_class_stage_features(features, mass, purity)
        components = module._evidence_components(
            features, mass, purity, class_features, F.normalize(self.train_bank[:1], dim=-1), weights
        )
        expected = ((first[:, 0] * second[:, 0]).sum(dim=-1) + 1.0) * 0.5
        torch.testing.assert_close(components["stability"], expected, atol=1e-6, rtol=1e-6)

    def test_single_candidate_is_not_falsely_stable(self):
        module = ECSASE(self.train_bank, self.test_bank, dim=self.dim, use_stability=False)
        features = F.normalize(torch.randn(1, 1, 1, 3, self.dim), dim=-1)
        mass = torch.ones(1, 1, 1, 3)
        purity = torch.ones_like(mass)
        class_features, weights = module._aggregate_class_stage_features(features, mass, purity)
        components = module._evidence_components(
            features, mass, purity, class_features, F.normalize(self.train_bank[:1], dim=-1), weights
        )
        torch.testing.assert_close(components["stability"], torch.zeros(1, 3))
        self.assertFalse(components["stability_available"].any())

    def test_disabled_stability_does_not_enter_calibrator(self):
        module = ECSASE(self.train_bank, self.test_bank, dim=self.dim, use_stability=False)
        components = {
            "stability": torch.zeros(2, 3),
            "coverage": torch.rand(2, 3),
            "confidence": torch.rand(2, 3),
            "discriminativeness": torch.rand(2, 3),
        }
        changed = dict(components)
        changed["stability"] = torch.ones(2, 3)
        first = module._calibrate_stage_evidence(components)
        second = module._calibrate_stage_evidence(changed)
        for lhs, rhs in zip(first, second):
            torch.testing.assert_close(lhs, rhs)

    def test_wrong_stage_text_reduces_discriminativeness_and_certainty(self):
        dim = 6
        bank = torch.eye(dim).reshape(2, 3, dim)
        module = ECSASE(bank, bank, dim=dim, use_stability=False)
        features = bank.reshape(2, 1, 1, 3, dim)
        mass = torch.ones(2, 1, 1, 3)
        purity = torch.ones_like(mass)
        class_features, weights = module._aggregate_class_stage_features(features, mass, purity)
        correct = module._evidence_components(
            features, mass, purity, class_features, bank, weights
        )
        wrong_bank = bank.roll(shifts=1, dims=1)
        wrong = module._evidence_components(
            features, mass, purity, class_features, wrong_bank, weights
        )
        self.assertGreater(
            correct["discriminativeness"].mean().item(),
            wrong["discriminativeness"].mean().item(),
        )
        correct_certainty = module._calibrate_stage_evidence(correct)[2]
        wrong_certainty = module._calibrate_stage_evidence(wrong)[2]
        self.assertGreater(correct_certainty.mean().item(), wrong_certainty.mean().item())

    def test_null_anchor_wins_for_unrelated_frames_and_semantic_scale_applies(self):
        dim = 4
        bank = torch.eye(dim)[:3].reshape(1, 3, dim)
        null = torch.eye(dim)[3]
        frames = null.reshape(1, 1, 1, dim).repeat(1, 1, 5, 1)
        query = frames[:, 0]
        module = ECSASE(
            bank, bank, dim=dim, null_text_train=null, null_text_test=null,
            position_prior_weight=0.0, semantic_scale=3.0, use_stability=False,
        )
        assignment = module._assign_support(frames, bank)
        self.assertTrue(torch.all(assignment[..., -1] > assignment[..., :-1].max(dim=-1).values))
        out = module(
            support_raw_view1=frames, query_raw=query, episode_class_ids=torch.tensor([0])
        )
        stage_score = torch.einsum(
            "bns,ns->bn",
            torch.einsum("bnsd,nsd->bns", out["query_stage_features"], out["stage_text_features"]),
            out["stage_weights"],
        )
        torch.testing.assert_close(out["semantic_logits"], 3.0 * stage_score)

    def test_shotwise_evidence_can_drive_penalty_matching(self):
        sase = ECSASE(
            self.train_bank,
            self.test_bank,
            dim=self.dim,
            assignment_mode="soft",
            projection_dim=16,
            adapter_enabled=False,
            use_discriminativeness=True,
        )
        evidence = sase(
            support_raw_view1=self.support_shots,
            support_raw_view2=self.support_shots.flip(dims=[2]),
            query_raw=self.query,
            episode_class_ids=self.class_ids,
        )
        base_distance = torch.rand(6, 5, 2, 8, 8)
        matcher = ECMM(dim=self.dim, version="v1", gate_raw_init=-4.0)
        output = matcher(
            query_features=self.query,
            support_proto=self.support_shots,
            base_distance=base_distance,
            stage_weights=evidence["stage_weights"],
            stage_text_features=evidence["stage_text_features"],
            semantic_summary=evidence["semantic_summary"],
            support_stage_assignment=evidence["support_stage_assignment_by_shot"],
            query_stage_assignment=evidence["query_stage_assignment"],
        )
        self.assertEqual(output["modulated_distance"].shape, base_distance.shape)
        self.assertTrue(torch.all(output["modulated_distance"] >= base_distance))


class ECMMTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(11)
        self.dim = 32
        self.base_distance = torch.rand(6, 5, 2, 8, 8)
        self.shot_distance = torch.rand(6, 5, 2, 8, 8)
        self.query = torch.randn(6, 8, self.dim)
        self.support = torch.randn(5, 8, self.dim)
        self.support_shots = torch.randn(5, 2, 8, self.dim)
        self.stage_weights = torch.softmax(torch.randn(5, 3), dim=-1)
        self.support_assignment = torch.softmax(torch.randn(5, 8, 3), dim=-1)
        self.support_assignment_shots = torch.softmax(torch.randn(5, 2, 8, 3), dim=-1)
        self.query_assignment = torch.softmax(torch.randn(6, 5, 8, 3), dim=-1)
        self.stage_text = torch.randn(5, 3, self.dim)
        self.summary = torch.randn(5, self.dim)

    def _run(self, module):
        return module(
            query_features=self.query,
            support_proto=self.support_shots,
            base_distance=self.base_distance,
            stage_weights=self.stage_weights,
            stage_text_features=self.stage_text,
            semantic_summary=self.summary,
            support_stage_assignment=self.support_assignment_shots,
            query_stage_assignment=self.query_assignment,
        )

    def test_v1_penalty_only_never_decreases_distance(self):
        module = ECMM(dim=self.dim, version="v1", gate_max=0.5)
        output = self._run(module)
        self.assertEqual(output["modulation"].shape, self.base_distance.shape)
        self.assertTrue(torch.all(output["modulated_distance"] >= self.base_distance))
        self.assertGreaterEqual(output["penalty"].min().item(), 0.0)
        self.assertEqual(output["stage_compatibility"].shape, self.base_distance.shape)
        self.assertEqual(output["mismatch_penalty"].shape, self.base_distance.shape)
        self.assertTrue(torch.isfinite(output["modulated_distance"]).all())

    def test_zero_safe_initialization_can_recover_otam_distance(self):
        module = ECMM(dim=self.dim, version="v1", gate_raw_init=-30.0)
        output = self._run(module)
        torch.testing.assert_close(
            output["modulated_distance"], self.base_distance, atol=1e-6, rtol=1e-6
        )

    def test_shotwise_penalty_shape_and_certainty_scaling(self):
        module = ECMM(dim=self.dim, gate_raw_init=-4.0)
        output = module(
            query_features=self.query,
            support_proto=self.support_shots,
            base_distance=self.shot_distance,
            stage_weights=self.stage_weights,
            stage_text_features=self.stage_text,
            semantic_summary=self.summary,
            support_stage_assignment=self.support_assignment_shots,
            query_stage_assignment=self.query_assignment,
            stage_certainty=torch.linspace(0.1, 0.9, 5),
        )
        self.assertEqual(output["modulated_distance"].shape, self.shot_distance.shape)
        self.assertEqual(output["stage_compatibility"].shape, self.shot_distance.shape)
        self.assertEqual(output["mismatch_penalty"].shape, self.shot_distance.shape)
        self.assertEqual(output["modulation_strength"].shape, (6, 5, 2, 1, 1))
        self.assertTrue(torch.all(output["modulated_distance"] >= self.shot_distance - 1e-7))

    def test_zero_certainty_or_real_stage_confidence_disables_modulation(self):
        module = ECMM(dim=self.dim, gate_raw_init=0.0)
        common = dict(
            query_features=self.query,
            support_proto=self.support_shots,
            base_distance=self.shot_distance,
            stage_weights=self.stage_weights,
            support_stage_assignment=self.support_assignment_shots,
            query_stage_assignment=self.query_assignment,
        )
        zero_certainty = module(**common, stage_certainty=torch.zeros(5))
        torch.testing.assert_close(zero_certainty["modulated_distance"], self.shot_distance)
        zero_query = dict(common)
        zero_query["query_stage_assignment"] = torch.zeros_like(self.query_assignment)
        torch.testing.assert_close(module(**zero_query)["modulated_distance"], self.shot_distance)
        zero_support = dict(common)
        zero_support["support_stage_assignment"] = torch.zeros_like(self.support_assignment_shots)
        torch.testing.assert_close(module(**zero_support)["modulated_distance"], self.shot_distance)

    def test_rejects_shot_averaged_support_assignment(self):
        module = ECMM(dim=self.dim)
        with self.assertRaisesRegex(ValueError, "\[N,K,T,S\]"):
            module(
                query_features=self.query,
                support_proto=self.support_shots,
                base_distance=self.shot_distance,
                stage_weights=self.stage_weights,
                support_stage_assignment=self.support_assignment,
                query_stage_assignment=self.query_assignment,
            )

    def test_task_context_is_not_available_in_corrected_ecmm(self):
        with self.assertRaises(ValueError):
            ECMM(dim=self.dim, use_task_context=True)


class ShotwiseOTAMTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(23)
        self.query = torch.randn(4, 5, 16)
        self.support = torch.randn(3, 2, 5, 16)

    @staticmethod
    def fake_otam(distance):
        return distance.mean(dim=(-1, -2))

    def test_frame_distance_shape_and_manual_value(self):
        distance = shotwise_frame_distance(self.query, self.support)
        self.assertEqual(distance.shape, (4, 3, 2, 5, 5))
        manual = 1.0 - F.normalize(self.query[0, 1], dim=0).dot(
            F.normalize(self.support[2, 1, 3], dim=0)
        )
        torch.testing.assert_close(distance[0, 2, 1, 1, 3], manual)

    def test_shotwise_otam_matches_manual_average(self):
        distance = shotwise_frame_distance(self.query, self.support)
        output = shotwise_bidirectional_otam(distance, self.fake_otam)
        manual_shot = 2.0 * distance.mean(dim=(-1, -2))
        torch.testing.assert_close(output["shot_distance"], manual_shot)
        torch.testing.assert_close(output["logits"], -manual_shot.mean(dim=-1))

    def test_shot_permutation_invariant_and_class_permutation_equivariant(self):
        base = shotwise_otam_logits(self.query, self.support, self.fake_otam)["logits"]
        shot_order = torch.tensor([1, 0])
        shot_perm = shotwise_otam_logits(self.query, self.support[:, shot_order], self.fake_otam)["logits"]
        torch.testing.assert_close(base, shot_perm, atol=1e-6, rtol=1e-6)
        class_order = torch.tensor([2, 0, 1])
        class_perm = shotwise_otam_logits(self.query, self.support[class_order], self.fake_otam)["logits"]
        torch.testing.assert_close(base[:, class_order], class_perm, atol=1e-6, rtol=1e-6)

    def test_k1_matches_direct_bidirectional_otam(self):
        distance = shotwise_frame_distance(self.query, self.support[:, :1])
        output = shotwise_bidirectional_otam(distance, self.fake_otam)
        direct = self.fake_otam(distance[:, :, 0]) + self.fake_otam(
            distance[:, :, 0].transpose(-1, -2)
        )
        torch.testing.assert_close(output["class_distance"], direct)


class ECSATMModeTest(unittest.TestCase):
    def test_mode_logits_contract(self):
        base = torch.randn(4, 3)
        modulated = torch.randn(4, 3)
        semantic = torch.randn(4, 3)
        torch.testing.assert_close(select_ec_satm_logits("analysis_only", base, modulated, semantic), base)
        torch.testing.assert_close(select_ec_satm_logits("semantic_only", base, modulated, semantic), semantic)
        torch.testing.assert_close(select_ec_satm_logits("matching_only", base, modulated, semantic), modulated)
        torch.testing.assert_close(select_ec_satm_logits("full", base, modulated, semantic), modulated)


class HMDB51ConfigContractTest(unittest.TestCase):
    def _configs(self, directory):
        return sorted((ROOT_DIR / "configs" / "frozen_main" / "hmdb51" / directory).glob("*.yaml"))

    def test_a0_a4_c0_have_explicit_aggregation_and_modes(self):
        definitions = {
            "C0_official_prototype_otam": (False, False, False, "analysis_only", None),
            "A0_shotwise_otam": (True, False, False, "analysis_only", None),
            "A1_static_sase": (True, True, False, "semantic_only", False),
            "A2_sase_v2": (True, True, False, "semantic_only", False),
            "A3_ec_sase": (True, True, False, "semantic_only", True),
            "A4_ec_sase_ec_mm": (True, True, True, "full", True),
        }
        for directory, expected in definitions.items():
            paths = self._configs(directory)
            self.assertEqual(len(paths), 3, directory)
            for path in paths:
                train = (yaml.safe_load(path.read_text(encoding="utf-8")) or {})["TRAIN"]
                actual = (
                    train["SHOTWISE_OTAM_ENABLE"], train["EC_SASE_ENABLE"],
                    train["ECMM_ENABLE"], train["EC_SATM_MODE"],
                    train.get("EC_SASE_USE_STABILITY"),
                )
                self.assertEqual(actual, expected, str(path))
                self.assertFalse(train["MERGE_BEFORE"])


class ECSATMFullContractTest(unittest.TestCase):
    def test_full_contract_fields_are_finite_and_shape_consistent(self):
        torch.manual_seed(31)
        dim = 12
        support = torch.randn(3, 2, 5, dim)
        support_view2 = support + 0.01 * torch.randn_like(support)
        query = torch.randn(4, 5, dim)
        stage_bank = torch.randn(6, 3, dim)
        class_ids = torch.tensor([0, 2, 4])
        sase = ECSASE(stage_bank, stage_bank, dim=dim)
        evidence = sase(
            support_raw_view1=support,
            support_raw_view2=support_view2,
            query_raw=query,
            episode_class_ids=class_ids,
        )
        base_distance = shotwise_frame_distance(query, support)
        ecmm = ECMM(dim=dim, gate_raw_init=-2.0)
        mm = ecmm(
            query_features=query,
            support_proto=support,
            base_distance=base_distance,
            stage_weights=evidence["stage_weights"],
            semantic_summary=evidence["semantic_summary"],
            support_stage_assignment=evidence["support_stage_assignment_by_shot"],
            query_stage_assignment=evidence["query_stage_assignment"],
            stage_certainty=evidence["stage_certainty"],
        )
        fake_otam = lambda distance: distance.mean(dim=(-1, -2))
        base_otam = shotwise_bidirectional_otam(base_distance, fake_otam)
        modulated_otam = shotwise_bidirectional_otam(mm["modulated_distance"], fake_otam)
        contract = {
            "logits": modulated_otam["logits"],
            "base_otam_logits": base_otam["logits"],
            "stage_weights": evidence["stage_weights"],
            "stage_certainty": evidence["stage_certainty"],
            "stage_evidence": evidence["stage_evidence"],
            "support_assignment_v1": evidence["support_assignment_v1"],
            "support_assignment_v2": evidence["support_assignment_v2"],
            "query_assignment": evidence["query_assignment"],
            "stage_compatibility": mm["stage_compatibility"],
            "mismatch_penalty": mm["mismatch_penalty"],
            "modulation_strength": mm["modulation_strength"],
            "base_distance": base_distance,
            "modulated_distance": mm["modulated_distance"],
        }
        for key, value in contract.items():
            self.assertTrue(torch.isfinite(value).all(), key)
        self.assertEqual(contract["logits"].shape, (4, 3))
        self.assertEqual(contract["base_otam_logits"].shape, (4, 3))
        self.assertEqual(contract["support_assignment_v1"].shape, (3, 2, 5, 4))
        self.assertEqual(contract["query_assignment"].shape, (4, 3, 5, 4))
        self.assertEqual(contract["stage_compatibility"].shape, (4, 3, 2, 5, 5))
        self.assertTrue(torch.all(contract["modulated_distance"] >= contract["base_distance"] - 1e-7))
        labels = torch.tensor([0, 1, 2, 0])
        loss = F.cross_entropy(contract["logits"], labels) + 0.1 * F.cross_entropy(
            evidence["semantic_logits"], labels
        )
        loss.backward()
        self.assertIsNotNone(sase.evidence_weight_raw.grad)
        self.assertTrue(torch.isfinite(sase.evidence_weight_raw.grad).all())
        self.assertIsNotNone(ecmm.lambda_raw.grad)
        self.assertTrue(torch.isfinite(ecmm.lambda_raw.grad).all())


if __name__ == "__main__":
    unittest.main()
