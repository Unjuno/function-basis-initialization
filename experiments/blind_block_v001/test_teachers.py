"""Essential teacher numerical/isolation checks using nonproduction fixtures.

No production development, confirmation, or out-of-family teacher is trained.
The real config is copied and every root seed is replaced before any generation.
No result files are written by these tests.
"""
import copy
import hashlib
import json
from pathlib import Path
import unittest
from unittest import mock

import numpy as np

import teachers


def fixture_config():
    q = json.loads((Path(__file__).with_name("config.json")).read_text())
    q["root_seeds"] = {name: 99170000 + i for i, name in enumerate(q["root_seeds"])}
    q["teacher"]["n_train"] = 64
    q["teacher"]["max_nfev"] = 3
    for split in teachers.SPLIT_CODES:
        q[split]["per_family"] = 1
    return q


class TeacherTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.q = fixture_config()
        cls.specs = teachers.specifications(cls.q, "development")
        cls.spec = cls.specs[0]
        cls.record = teachers.train_teacher(cls.spec, cls.q)

    def test_specifications_reproduce_and_all_roots_are_fixture_only(self):
        production = json.loads((Path(__file__).with_name("config.json")).read_text())
        self.assertTrue(set(self.q["root_seeds"].values()).isdisjoint(production["root_seeds"].values()))
        self.assertEqual(self.specs, teachers.specifications(self.q, "development"))
        all_specs = [s for split in teachers.SPLIT_CODES for s in teachers.specifications(self.q, split)]
        self.assertEqual(len(all_specs), 10)
        self.assertEqual(len({s["id"] for s in all_specs}), len(all_specs))
        self.assertEqual(len({s["fit_seed"] for s in all_specs}), len(all_specs))
        for spec in all_specs:
            self.assertRegex(spec["id"], r"^bb-[0-9a-f]{32}$")
            self.assertTrue(0 <= spec["fit_seed"] < 2**63 - 1)
            self.assertEqual(len(spec["acts"]), 16)
            self.assertTrue(all(spec["acts"].count(a) == 4 for a in teachers.ACTIVATIONS))
            p = spec["target"]
            for name, limits in teachers.TARGET_RANGES.items():
                value = abs(p["chirp"]) if name == "chirp_magnitude" else p[name]
                self.assertGreaterEqual(value, limits[0])
                self.assertLessEqual(value, limits[1])
            raw = teachers._raw_target(spec["family"], p, np.linspace(-4.0, 4.0, 31))
            self.assertTrue(np.all(np.isfinite(raw)))
            self.assertGreater(float(np.std(raw)), 1e-12)

    def test_opaque_id_and_fit_seed_streams_independent_of_teacher(self):
        q = copy.deepcopy(self.q)
        q["root_seeds"]["development"] += 137
        changed_teacher = teachers.specifications(q, "development")[0]
        self.assertEqual(changed_teacher["id"], self.spec["id"])
        self.assertEqual(changed_teacher["fit_seed"], self.spec["fit_seed"])
        self.assertNotEqual(changed_teacher["identity"], self.spec["identity"])
        self.assertNotEqual(changed_teacher["target"], self.spec["target"])
        q = copy.deepcopy(self.q)
        q["root_seeds"]["opaque_ids"] += 137
        changed_id = teachers.specifications(q, "development")[0]
        self.assertNotEqual(changed_id["id"], self.spec["id"])
        self.assertEqual(changed_id["fit_seed"], self.spec["fit_seed"])
        self.assertEqual(changed_id["target"], self.spec["target"])
        q = copy.deepcopy(self.q)
        q["root_seeds"]["fit_ids"] += 137
        changed_fit = teachers.specifications(q, "development")[0]
        self.assertNotEqual(changed_fit["fit_seed"], self.spec["fit_seed"])
        self.assertEqual(changed_fit["id"], self.spec["id"])
        self.assertEqual(changed_fit["target"], self.spec["target"])

    def test_full_network_analytic_jacobian(self):
        rng = np.random.default_rng(993177)
        p = rng.uniform(-1.0, 1.0, 50)
        x = np.array([-1.73, -0.61, 0.17, 0.91, 1.71], dtype=np.float64)
        # Central differences are not interpreted at ReLU kink points.
        for i, act in enumerate(self.spec["acts"]):
            if act == "relu":
                self.assertGreater(np.min(np.abs(p[3 * i] * x + p[3 * i + 1])), 1e-4)
        _, analytic = teachers._full_forward(p, self.spec["acts"], self.spec["head"], x, jac=True)
        numerical = np.empty_like(analytic)
        step = 1e-6
        for k in range(50):
            plus, minus = p.copy(), p.copy()
            plus[k] += step
            minus[k] -= step
            yp = teachers._full_forward(plus, self.spec["acts"], self.spec["head"], x)
            ym = teachers._full_forward(minus, self.spec["acts"], self.spec["head"], x)
            numerical[:, k] = (yp - ym) / (2 * step)
        np.testing.assert_allclose(analytic, numerical, rtol=2e-5, atol=1e-7)

    def test_teacher_fit_is_full_head_and_preserves_all_coefficients(self):
        record = self.record
        self.assertEqual(len(record["bundle"]["p"]), 50)
        self.assertEqual(len(record["p0"]), 50)
        self.assertEqual(len(record["bundle"]["head"]), 7)
        self.assertEqual(record["bundle"]["head"], self.spec["head"])
        self.assertEqual(record["training"]["optimized_block_scalars"], 50)
        self.assertEqual(record["training"]["fixed_head_scalars"], 7)
        p0 = np.array(record["p0"])
        self.assertEqual(len({tuple(v) for v in p0[:48].reshape(16, 3)[:, :2]}), 16)
        x = teachers._midpoints(self.q["teacher"]["n_train"], self.q["observations"]["domain"])
        reference = teachers.reference_target(record, x)
        self.assertAlmostEqual(float(reference.mean()), 0.0, places=13)
        self.assertAlmostEqual(float(reference.std(ddof=0)), 1.0, places=13)
        expected_rmse = np.sqrt(np.mean((teachers.full_predict(record, x) - reference) ** 2))
        self.assertAlmostEqual(record["training"]["train_rmse"], expected_rmse, places=13)
        self.assertLessEqual(record["training"]["train_rmse"], record["training"]["initial_rmse"] + 1e-12)
        self.assertFalse(np.array_equal(record["p0"], record["bundle"]["p"]))
        self.assertLessEqual(record["training"]["nfev"], self.q["teacher"]["max_nfev"])
        self.assertEqual(record["training"]["residual_calls"], record["training"]["nfev"])
        self.assertEqual(record["training"]["jacobian_calls"], record["training"]["njev"])
        self.assertEqual(record["training"]["output_ls_calls"], 1)
        self.assertEqual(len(record["training"]["active_mask"]), 50)
        self.assertLessEqual(np.max(np.abs(record["bundle"]["p"])), self.q["teacher"]["bound"])
        encoded = json.dumps(record["bundle"]["head"], sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
        self.assertEqual(record["head_sha256"], hashlib.sha256(encoded).hexdigest())
        json.dumps(record, allow_nan=False)

    def test_budget_stop_is_returned_without_retry_or_filter(self):
        q = copy.deepcopy(self.q)
        q["teacher"]["max_nfev"] = 1
        stopped = teachers.train_teacher(self.spec, q)
        self.assertEqual(stopped["training"]["status"], 0)
        self.assertFalse(stopped["training"]["success"])
        self.assertEqual(stopped["training"]["nfev"], 1)
        self.assertEqual(stopped["training"]["output_ls_calls"], 1)
        np.testing.assert_array_equal(stopped["bundle"]["p"], stopped["p0"])
        self.assertEqual(stopped["id"], self.spec["id"])

    def test_observation_boundary_exact_keys_no_test_generation(self):
        with mock.patch.object(teachers, "evaluation_inputs", side_effect=AssertionError("test leakage")):
            obs = teachers.observations(self.record, self.q)
        self.assertEqual(set(obs), {"id", "fit_seed", "x", "y", "xv", "yv", "mu", "sd"})
        self.assertEqual(obs["x"].shape, (96,))
        self.assertEqual(obs["xv"].shape, (96,))
        self.assertTrue(all(obs[key].dtype == np.float64 for key in ("x", "y", "xv", "yv")))
        self.assertEqual(np.intersect1d(obs["x"], obs["xv"]).size, 0)
        raw = teachers.block_predict(self.record, obs["x"])
        self.assertEqual(obs["mu"], float(raw.mean()))
        self.assertEqual(obs["sd"], max(float(raw.std()), self.q["observations"]["scale_floor"]))
        np.testing.assert_allclose(obs["y"] * obs["sd"] + obs["mu"], raw, rtol=0, atol=1e-14)
        private_changed = copy.deepcopy(self.record)
        private_changed["family"] = "not_visible"
        private_changed["spec"]["family"] = "not_visible"
        private_changed["spec"]["target"] = {"not_visible": 1.0}
        private_changed["bundle"]["head"] = [0.0] * 7
        obs_changed = teachers.observations(private_changed, self.q)
        for key in obs:
            np.testing.assert_array_equal(obs[key], obs_changed[key])

    def test_held_out_fixture_grids_are_deterministic_disjoint_and_stratified(self):
        obs = teachers.observations(self.record, self.q)
        evaluation = teachers.evaluation_inputs(self.record, self.q)
        again = teachers.evaluation_inputs(self.record, self.q)
        self.assertEqual(set(evaluation), {"xt", "xo"})
        np.testing.assert_array_equal(evaluation["xt"], again["xt"])
        np.testing.assert_array_equal(evaluation["xo"], again["xo"])
        self.assertEqual(evaluation["xt"].shape, (512,))
        self.assertEqual(evaluation["xo"].shape, (512,))
        forbidden = np.concatenate([obs["x"], obs["xv"], teachers._midpoints(64, 2.0)])
        self.assertEqual(np.intersect1d(evaluation["xt"], forbidden).size, 0)
        self.assertEqual(np.intersect1d(evaluation["xo"], forbidden).size, 0)
        self.assertEqual(np.intersect1d(evaluation["xt"], evaluation["xo"]).size, 0)
        for values, low, high, n in ((evaluation["xt"], -2.0, 2.0, 512),
                                     (evaluation["xo"][:256], -4.0, -2.0, 256),
                                     (evaluation["xo"][256:], 2.0, 4.0, 256)):
            edges = np.linspace(low, high, n + 1)
            self.assertTrue(np.all(values > edges[:-1]))
            self.assertTrue(np.all(values < edges[1:]))
            self.assertEqual(len(np.unique(values)), n)

    def test_fixed_head_error_bounds_and_constant_ablation_broadcast(self):
        rng = np.random.default_rng(993178)
        x, z1, z2 = rng.uniform(-4.0, 4.0, (3, 101))
        head = self.spec["head"]
        difference = np.abs(teachers.head_predict(head, x, z1) - teachers.head_predict(head, x, z2))
        local = np.abs(z1 - z2)
        upper = 1.0 + head[0] * head[4]
        self.assertTrue(np.all(difference + 1e-14 >= local))
        self.assertTrue(np.all(difference <= upper * local + 1e-14))
        self.assertLessEqual(upper, 1.9)
        self.assertEqual(teachers.head_predict(head, x, 0.7).shape, x.shape)


if __name__ == "__main__":
    unittest.main()
