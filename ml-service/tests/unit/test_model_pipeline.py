"""Unit checks for the shared landmark formula and fingerspelling data path."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys
import unittest

import numpy as np

ML_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ML_ROOT / "src"))


def load_script(module_name: str, path: Path):
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"could not load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


normalise_module = load_script(
    "normalise_under_test", ML_ROOT / "src/signml/features/normalise.py"
)
train_module = load_script("train_baseline_under_test", ML_ROOT / "scripts/train_baseline.py")
importer_module = load_script("import_isl_alphabet_under_test", ML_ROOT / "scripts/import_isl_alphabet.py")


class LandmarkNormalisationTests(unittest.TestCase):
    def test_shared_fixture_matches_formula(self):
        fixture_path = ML_ROOT.parent / "contracts/fixtures/landmark_normalisation.json"
        fixture = json.loads(fixture_path.read_text(encoding="utf-8"))
        actual = normalise_module.normalise_landmarks(np.asarray(fixture["input"], dtype=np.float32))
        np.testing.assert_allclose(actual, np.asarray(fixture["expected"], dtype=np.float32), atol=1e-6)

    def test_translation_and_positive_scale_do_not_change_output(self):
        points = np.zeros((21, 3), dtype=np.float32)
        points[1] = [2.0, 0.0, 0.0]
        points[2] = [0.0, 4.0, 0.0]
        baseline = normalise_module.normalise_landmarks(points)
        translated_scaled = normalise_module.normalise_landmarks(points * 7.0 + [13.0, -2.0, 5.0])
        np.testing.assert_allclose(baseline, translated_scaled, atol=1e-6)

    def test_invalid_shape_nan_and_zero_size_are_rejected(self):
        with self.assertRaises(ValueError):
            normalise_module.normalise_landmarks(np.zeros((20, 3), dtype=np.float32))
        points = np.zeros((21, 3), dtype=np.float32)
        points[1, 0] = np.nan
        with self.assertRaises(ValueError):
            normalise_module.normalise_landmarks(points)
        with self.assertRaises(ValueError):
            normalise_module.normalise_landmarks(np.zeros((21, 3), dtype=np.float32))


class FingerspellingDataTests(unittest.TestCase):
    def test_contract_produces_all_letters_and_controls(self):
        vocabulary_path = ML_ROOT.parent / "contracts/sign-vocabulary.v1.json"
        vocabulary = json.loads(vocabulary_path.read_text(encoding="utf-8"))
        labels = train_module.labels_for_mode(vocabulary, "fingerspelling")
        self.assertEqual(len(labels), 28)
        self.assertEqual(set(labels), set("ABCDEFGHIJKLMNOPQRSTUVWXYZ") | {"SPACE", "UNKNOWN"})

    def test_training_rows_require_exact_finite_feature_vectors(self):
        labels = ["A", "SPACE", "UNKNOWN"]
        valid = {
            "mode": "fingerspelling",
            "label": "A",
            "signer": "S01",
            "features": [0.0] * 6,
        }
        selected = train_module.validate_rows([valid], "fingerspelling", labels, feature_size=6)
        self.assertEqual(len(selected), 1)
        self.assertEqual(selected[0]["features"].shape, (6,))
        with self.assertRaises(ValueError):
            train_module.validate_rows([{**valid, "features": [0.0]}], "fingerspelling", labels, 6)
        with self.assertRaises(ValueError):
            train_module.validate_rows(
                [{**valid, "features": [[0.0]] * 6}], "fingerspelling", labels, 6
            )
        with self.assertRaises(ValueError):
            train_module.validate_rows(
                [{**valid, "features": [float("nan")] * 6}], "fingerspelling", labels, 6
            )
        with self.assertRaises(ValueError):
            train_module.validate_rows([{**valid, "label": ["A"]}], "fingerspelling", labels, 6)

    def test_training_sampling_balances_labels_and_source_groups(self):
        labels = np.asarray([0] * 20 + [0] * 4 + [0] * 4 + [1] * 4 + [1] * 4)
        groups = np.asarray(
            ["external-unattributed"] * 20 + ["S01"] * 4 + ["S02"] * 4 + ["S01"] * 4 + ["S02"] * 4
        )
        chosen = train_module.balanced_training_indices(labels, groups, random_state=3)
        chosen_again = train_module.balanced_training_indices(labels, groups, random_state=3)
        np.testing.assert_array_equal(chosen, chosen_again)
        selected_labels = labels[chosen]
        counts = [int(np.count_nonzero(selected_labels == label)) for label in np.unique(selected_labels)]
        self.assertEqual(counts, [8, 8])
        for label in np.unique(selected_labels):
            selected_groups = groups[chosen][selected_labels == label]
            per_group = [int(np.count_nonzero(selected_groups == group)) for group in np.unique(selected_groups)]
            self.assertLessEqual(max(per_group) - min(per_group), 1)

    def test_external_archive_is_excluded_from_evaluation_fit(self):
        groups = np.asarray(["S01", "S02", "S03", "external-unattributed"])
        train_mask, test_mask = train_module.evaluation_masks(groups, "S03")
        self.assertEqual(groups[train_mask].tolist(), ["S01", "S02"])
        self.assertEqual(groups[test_mask].tolist(), ["S03"])

    def test_each_real_signer_must_cover_each_class(self):
        rows = [
            {"signer": "S01", "label": "A"},
            {"signer": "S01", "label": "SPACE"},
            {"signer": "S02", "label": "A"},
        ]
        missing = train_module.missing_labels_by_signer(rows, {"S01", "S02"}, ["A", "SPACE"])
        self.assertEqual(missing, {"S02": ["SPACE"]})

    def test_importer_accepts_only_expected_letter_image_paths(self):
        self.assertEqual(importer_module.archive_label("a/A12.jpg"), "A")
        self.assertEqual(importer_module.archive_label("J/J12.jpg"), "J")
        self.assertIn("J", importer_module.SKIP_DYNAMIC_LETTERS)
        self.assertIsNone(importer_module.archive_label("notes/readme.txt"))
        self.assertIsNone(importer_module.archive_label("../A/A12.jpg"))

    def test_still_pose_expands_to_expected_repeated_sequence(self):
        points = [[0.0, 0.0, 0.0] for _ in range(21)]
        points[1] = [2.0, 0.0, 0.0]
        sequence = importer_module.static_pose_sequence(points)
        self.assertEqual(sequence.shape, (30 * 63,))
        np.testing.assert_allclose(sequence[:63], sequence[63:126], atol=1e-6)
        self.assertAlmostEqual(float(sequence[3]), 1.0)


if __name__ == "__main__":
    unittest.main()
