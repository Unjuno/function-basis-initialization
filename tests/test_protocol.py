"""Protocol boundaries, selector inputs, and frozen-phase integration checks."""
from __future__ import annotations

import contextlib
import copy
import csv
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from fbi import benchmark, tasks
from fbi.model import forward, initialize, train


ROOT = Path(__file__).resolve().parents[1]


def pilot_config():
    return json.loads((ROOT / "configs" / "pilot_v001.json").read_text())


def tiny_config():
    config = pilot_config()
    config.update({
        "families": ["polynomial", "oscillatory"],
        "development_per_family": 1, "holdout_per_family": 1,
        "width": 4, "steps": 2, "checkpoints": [0, 2],
        "n_train": 8, "n_validation": 7, "n_test": 32,
        "recipes": ["relu_he", "sine_spectral"],
        "initialization_seeds": [7, 13], "selector_neighbors": 1,
    })
    return config


class TaskBoundaryTests(unittest.TestCase):
    def test_manifest_has_expected_independent_function_units(self):
        config = pilot_config()
        manifest = tasks.make_manifest(config)
        development = [t for t in manifest if t["split"] == "development"]
        holdout = [t for t in manifest if t["split"] == "holdout"]
        self.assertEqual((len(development), len(holdout)), (20, 30))
        self.assertEqual(len({t["task_id"] for t in manifest}), 50)
        self.assertEqual(len({tuple(t["identity"]) for t in manifest}), 50)
        self.assertTrue({t["task_id"] for t in development}.isdisjoint(
            {t["task_id"] for t in holdout}))
        self.assertEqual(tasks.make_manifest(config), manifest)
        fits_per_task = len(config["recipes"]) * len(config["initialization_seeds"])
        self.assertEqual((len(development) * fits_per_task,
                          len(holdout) * fits_per_task), (640, 960))

    def test_all_pilot_observation_locations_are_disjoint(self):
        config = pilot_config()
        for task in tasks.make_manifest(config):
            data = tasks.task_data(task, config)
            for a, b in (("train", "validation"), ("train", "test"),
                         ("validation", "test")):
                with self.subTest(task=task["task_id"], pair=(a, b)):
                    self.assertEqual(np.intersect1d(data[a + "_x"],
                                                    data[b + "_x"]).size, 0)

    def test_normalization_ignores_shifted_validation_and_test_targets(self):
        config = tiny_config()
        task = tasks.make_manifest(config)[0]

        def synthetic(_task, x):
            # Deliberately very different held-out values expose pooled scaling.
            offset = 0.0 if len(x) == config["n_train"] else 10000.0
            return x * x + 0.4 * x + offset

        with mock.patch.object(tasks, "evaluate_function", side_effect=synthetic):
            data = tasks.task_data(task, config)
        raw_training = synthetic(task, data["train_x"])
        self.assertAlmostEqual(data["target_mean"], raw_training.mean(), places=14)
        self.assertAlmostEqual(data["target_scale"], raw_training.std(), places=14)
        self.assertAlmostEqual(data["train_y"].mean(), 0.0, places=14)
        self.assertAlmostEqual(data["train_y"].std(), 1.0, places=14)
        for split in ("validation", "test"):
            expected = (synthetic(task, data[split + "_x"]) - raw_training.mean()) / raw_training.std()
            np.testing.assert_allclose(data[split + "_y"], expected, rtol=0, atol=1e-10)
            self.assertGreater(float(data[split + "_y"].mean()), 1000.0)

    def test_overlapping_train_test_grid_is_rejected(self):
        config = tiny_config()
        config["n_test"] = config["n_train"]
        with self.assertRaisesRegex(ValueError, "overlap"):
            tasks.task_data(tasks.make_manifest(config)[0], config)


class DescriptorAndSelectorTests(unittest.TestCase):
    def test_spectrum_peak_has_angular_frequency_units(self):
        x = -1 + 2 * (np.arange(128) + 0.5) / 128
        _, (frequencies, probabilities) = tasks.describe_training(x, np.sin(7 * np.pi * x + 0.3))
        self.assertAlmostEqual(float(frequencies[np.argmax(probabilities)]), 7 * np.pi, places=11)
        self.assertAlmostEqual(float(probabilities.sum()), 1.0, places=14)
        low, _ = tasks.describe_training(x, np.sin(2 * np.pi * x))
        high, _ = tasks.describe_training(x, np.sin(9 * np.pi * x))
        self.assertGreater(high[3], low[3])

    def test_descriptors_ignore_positive_affine_target_units(self):
        x = np.linspace(-1, 1, 128)
        y = np.sin(5 * np.pi * x) + 0.2 * x
        original, spectrum = tasks.describe_training(x, y)
        transformed, other_spectrum = tasks.describe_training(x, 17 * y + 203)
        np.testing.assert_allclose(original, transformed, rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(spectrum[1], other_spectrum[1], rtol=1e-10, atol=1e-12)

    def test_constant_and_nonuniform_observations(self):
        x = np.linspace(-1, 1, 16)
        features, (_, probabilities) = tasks.describe_training(x, np.ones(16))
        self.assertTrue(np.all(np.isfinite(features)))
        self.assertAlmostEqual(float(probabilities.sum()), 1.0)
        x[3] += 0.01
        with self.assertRaisesRegex(ValueError, "uniform"):
            tasks.describe_training(x, np.ones(16))

    def test_selector_uses_development_validation_medians(self):
        features = np.zeros((2, len(tasks.FEATURE_NAMES)))
        features[1, 0] = 2
        errors = np.array([[[1, 1, 1000], [2, 2, 2]],
                           [[8, 8, 8], [1, 1, 1]]], dtype=float)
        recipes = ["relu_he", "tanh_xavier"]
        selector = tasks.fit_selector(features, errors, recipes, neighbors=1, floor=1e-12)
        self.assertEqual(tasks.choose_recipe(selector, features[0]), "relu_he")
        self.assertEqual(tasks.choose_recipe(selector, features[1]), "tanh_xavier")
        # A large individual seed must not substitute for the per-function median.
        self.assertAlmostEqual(selector["development_log_errors"][0][0], np.log(1 + 1e-12))
        self.assertFalse(any("family" in name or "test" in name for name in selector))
        # Unrelated metadata cannot influence a selector whose query is just observations.
        poisoned_metadata = copy.deepcopy(selector)
        poisoned_metadata.update({"family": "oscillatory", "test_errors": [-1e100, 1e100]})
        self.assertEqual(tasks.choose_recipe(poisoned_metadata, features[0]), "relu_he")
        changed = errors.copy()
        changed[0, 0, :] = 20
        refit = tasks.fit_selector(features, changed, recipes, neighbors=1, floor=1e-12)
        self.assertEqual(tasks.choose_recipe(refit, features[0]), "tanh_xavier")

    def test_ties_are_stable_for_neighbors_and_recipes(self):
        features = np.zeros((2, len(tasks.FEATURE_NAMES)))
        features[:, 0] = [-1, 1]
        recipes = ["relu_he", "tanh_xavier"]
        errors = np.array([[[1], [4]], [[4], [1]]], dtype=float)
        selector = tasks.fit_selector(features, errors, recipes, neighbors=1, floor=1e-12)
        query = np.zeros(len(tasks.FEATURE_NAMES))
        self.assertEqual(tasks.choose_recipe(selector, query), recipes[0])
        tied = tasks.fit_selector(features, np.ones_like(errors), recipes, neighbors=2, floor=1e-12)
        self.assertEqual(tied["global_recipe"], recipes[0])
        self.assertEqual(tasks.choose_recipe(tied, query), recipes[0])


class PhaseIntegrityTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.config = tiny_config()
        self.config_path = self.root / "config.json"
        self.config_path.write_text(json.dumps(self.config))
        self.output = self.root / "results"
        with contextlib.redirect_stdout(io.StringIO()):
            self.development = benchmark.run(self.config_path, self.output, "development")

    def holdout(self):
        with contextlib.redirect_stdout(io.StringIO()):
            return benchmark.run(self.config_path, self.output, "holdout")

    def test_tiny_phases_complete_and_development_test_metrics_are_blank(self):
        with (self.output / "development" / "metrics.csv").open() as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual(len(rows), 8)
        self.assertTrue(all(row["test_nmse"] == "" for row in rows))
        receipt = self.holdout()
        self.assertEqual((receipt["functions"], receipt["fits"], receipt["failed_fits"]), (2, 8, 0))
        self.assertEqual(receipt["selector_sha256"], self.development["selector_sha256"])
        choices = json.loads((self.output / "holdout" / "choices.json").read_text())
        selector = json.loads((self.output / "selector.json").read_text())
        for task_id, choice in choices.items():
            self.assertEqual(choice["feature_selected"], tasks.choose_recipe(
                selector, np.array(choice["training_features"])))
            self.assertIn("holdout", task_id)

    def test_changed_config_is_rejected_before_creating_holdout(self):
        changed = dict(self.config, learning_rate=0.02)
        self.config_path.write_text(json.dumps(changed))
        with self.assertRaisesRegex(ValueError, "configuration"):
            self.holdout()
        self.assertFalse((self.output / "holdout").exists())

    def test_changed_numerical_source_is_rejected(self):
        identity = benchmark.implementation_identity()
        identity["sha256"] = "0" * 64
        with mock.patch.object(benchmark, "implementation_identity", return_value=identity):
            with self.assertRaisesRegex(ValueError, "source"):
                self.holdout()
        self.assertFalse((self.output / "holdout").exists())

    def test_changed_recorded_manifest_is_rejected(self):
        manifest_path = self.output / "manifest.json"
        manifest = json.loads(manifest_path.read_text())
        manifest[0]["parameters"]["polynomial"][0] += 1
        manifest_path.write_text(json.dumps(manifest))
        with self.assertRaisesRegex(ValueError, "manifest"):
            self.holdout()

    def test_selector_content_cannot_change_after_freeze(self):
        path = self.output / "selector.json"
        selector = json.loads(path.read_text())
        selector["development_log_errors"][0][0] += 100
        path.write_text(json.dumps(selector))
        with self.assertRaises(ValueError):
            self.holdout()
        self.assertFalse((self.output / "holdout").exists())

    def test_completed_development_cannot_be_overwritten(self):
        with self.assertRaises(FileExistsError):
            benchmark.run(self.config_path, self.output, "development")

    def test_evaluation_failure_is_penalized_and_logged(self):
        def overflow_on_validation(params, codes, x):
            prediction = forward(params, codes, x)
            if len(x) == self.config["n_validation"]:
                prediction[0, 0] = np.inf
            return prediction

        with mock.patch.object(benchmark, "forward", side_effect=overflow_on_validation):
            receipt = self.holdout()
        self.assertEqual(receipt["failed_fits"], 2)
        failures = json.loads((self.output / "holdout" / "failures.json").read_text())
        self.assertTrue(failures, "evaluation divergence must have a preserved reason")
        with (self.output / "holdout" / "metrics.csv").open() as handle:
            failed = [r for r in csv.DictReader(handle) if r["status"] == "diverged"]
        self.assertEqual(len(failed), 2)
        for row in failed:
            self.assertEqual(float(row["validation_nmse"]), self.config["divergence_penalty"])
            self.assertEqual(float(row["test_nmse"]), self.config["divergence_penalty"])
            self.assertTrue(any(f["task_id"] == row["task_id"] for f in failures))


class NumericalFailureTests(unittest.TestCase):
    def test_isolated_divergence_preserves_failed_run_and_successful_neighbor(self):
        config = tiny_config()
        data = tasks.task_data(tasks.make_manifest(config)[0], config)
        _, spectrum = tasks.describe_training(data["train_x"], data["train_y"])
        params, codes = initialize(["relu_he", "sine_spectral"], [7, 7],
                                   config["width"], data["train_x"], spectrum)
        isolated = {key: value[:1] for key, value in params.items()}
        success = train(isolated, codes[:1], data["train_x"], data["train_y"],
                        steps=config["steps"], learning_rate=config["learning_rate"],
                        checkpoints=config["checkpoints"])
        with mock.patch.object(benchmark, "train", side_effect=[
                FloatingPointError("batch overflow"), success, FloatingPointError("isolated overflow")]):
            result, statuses, _, failures = benchmark.fit_task(params, codes, data, config)
        self.assertEqual(statuses, ["ok", "diverged"])
        np.testing.assert_allclose(result.losses[:, 0], success.losses[:, 0])
        np.testing.assert_array_equal(result.losses[:, 1], config["divergence_penalty"])
        for key in params:
            np.testing.assert_array_equal(result.final_params[key][1], params[key][1])
        self.assertTrue(any(f["run"] == 1 for f in failures))

    def test_programming_errors_are_not_silently_counted_as_numerical_divergence(self):
        config = tiny_config()
        data = tasks.task_data(tasks.make_manifest(config)[0], config)
        params, codes = initialize(["relu_he"], [7], config["width"], data["train_x"])
        with mock.patch.object(benchmark, "train", side_effect=ValueError("shape bug")):
            with self.assertRaisesRegex(ValueError, "shape bug"):
                benchmark.fit_task(params, codes, data, config)


if __name__ == "__main__":
    unittest.main()
