"""Independent artificial fixtures; no scientific teacher or test grid is used.

Run from this directory with ``python -B -m unittest -v test_models``.
The fixtures use unrelated seeds and reduce only optimizer iterations to two.
"""
from __future__ import annotations

import copy
import hashlib
import itertools
import json
import unittest
from unittest.mock import patch

import numpy as np

import fitter
import models


def fixture_config():
    return dict(
        fitting=dict(activations=["relu", "sin", "tanh", "gaussian"],
                     bank_size=32, development_starts=3, online_starts=2,
                     development_max_nfev=2, max_nfev=2, bound=20., rcond=1e-10,
                     ftol=1e-9, xtol=1e-9, gtol=1e-9),
        thresholds=dict(rmse=.01, max_abs=.05, max_scalar_ratio=.5, max_json_ratio=.5),
        arms=["warm", "cold", "scrambled"], scramble_seed=371009)


def fixture_observations():
    x = np.linspace(-1.8, 1.8, 23)
    xv = np.linspace(-1.75, 1.75, 19) + .0123

    def signal(z):
        return np.sin(1.3 * z) + .12 * z * z - .2 * np.tanh(.8 * z)

    return dict(id="artificial-target", fit_seed=371010, x=x, y=signal(x),
                xv=xv, yv=signal(xv), mu=.37, sd=1.4)


def fixture_development():
    """Synthetic coefficient records, not fits to any scientific teacher."""
    rng = np.random.default_rng(371011)
    result = []
    for donor in range(32):
        records, chosen = [], {}
        for arm in models.candidate_bank():
            chosen[str(arm["id"])] = len(records)
            for start in range(1 if arm["top"] == "affine" else 3):
                p = models.random_parameters(arm, rng, 20.)
                p[models.output_indices(arm)] = rng.uniform(-.7, .7, len(models.output_indices(arm)))
                # Last donor is deliberately a poor fit: it must still be kept.
                error = 100. + start if donor == 31 else .02 + .01 * start
                records.append(dict(arm="dev", graph_id=arm["id"], start=start,
                                    donor_id=None, bank_index=start, slots=arm["slots"],
                                    p0=p.tolist(), p=p.tolist(),
                                    initial_train=[error, error], initial_val=[error, error],
                                    train=[error, error], val=[error, error],
                                    nfev=0, njev=0, residual_calls=0, jacobian_calls=0,
                                    status=100 if arm["top"] == "affine" else 0,
                                    cpu_seconds=0., wall_seconds=0.))
        result.append(dict(id=f"artificial-donor-{donor:02d}", fit_seed=371100 + donor,
                           mu=.01 * donor - .1, sd=.8 + .01 * donor,
                           records=records, by_graph=chosen, cost={}))
    return result


def independent_rng(seed, *parts):
    text = json.dumps([int(seed), *parts], separators=(",", ":")).encode("utf-8")
    return np.random.default_rng(int.from_bytes(hashlib.sha256(text).digest()[:8], "little"))


class ModelTests(unittest.TestCase):
    def test_frozen_candidate_order_and_slots(self):
        bank = models.candidate_bank()
        acts = ["relu", "sin", "tanh", "gaussian"]
        self.assertEqual(len(bank), 39)
        self.assertEqual([a["id"] for a in bank], list(range(39)))
        self.assertEqual(len({a["name"] for a in bank}), 39)
        self.assertEqual(bank[0], dict(id=0, name="affine", top="affine", acts=[], slots=2))
        self.assertEqual([a["acts"] for a in bank[1:5]], [[s] for s in acts])
        self.assertEqual([a["acts"] for a in bank[5:15]],
                         [list(s) for s in itertools.combinations_with_replacement(acts, 2)])
        self.assertEqual([a["acts"] for a in bank[15:31]],
                         [list(s) for s in itertools.product(acts, repeat=2)])
        self.assertTrue(all(a["top"] == "chain" for a in bank[15:31]))
        self.assertEqual([a["slots"] for a in bank], [2] + [5] * 4 + [8] * 26 + [11] * 4 + [14] * 4)
        self.assertEqual([a["acts"] for a in bank[31:]], [[s] * w for w in (3, 4) for s in acts])
        # Returned dictionaries/lists cannot mutate later calls.
        bank[1]["acts"].append("sin")
        self.assertEqual(models.candidate_bank()[1]["acts"], ["relu"])

    def test_analytic_jacobians_and_output_basis_all_graphs(self):
        rng = np.random.default_rng(371012)
        x = rng.uniform(-1.7, 1.7, 31)
        for arm in models.candidate_bank():
            with self.subTest(graph=arm["id"]):
                p = models.random_parameters(arm, rng, 20.)
                out = models.output_indices(arm)
                p[out] = rng.uniform(-1.1, 1.1, len(out))
                y, jac = models.predict(p, arm, x, jac=True)
                numerical = np.empty_like(jac)
                for j in range(len(p)):
                    step = 1e-6 * max(1., abs(p[j]))
                    plus, minus = p.copy(), p.copy()
                    plus[j] += step
                    minus[j] -= step
                    numerical[:, j] = (models.predict(plus, arm, x) - models.predict(minus, arm, x)) / (2 * step)
                np.testing.assert_allclose(jac, numerical, rtol=3e-6, atol=3e-7)
                np.testing.assert_allclose(y, models.basis(p, arm, x) @ p[out], rtol=2e-14, atol=2e-14)
                np.testing.assert_array_equal(jac[:, out], models.basis(p, arm, x))

    def test_calibration_is_one_ls_copy_then_clip(self):
        rng, q = np.random.default_rng(371013), fixture_config()
        x = np.linspace(-1.3, 1.3, 41)
        for arm in models.candidate_bank():
            p = models.random_parameters(arm, rng, 20.)
            before = p.copy()
            matrix = models.basis(p, arm, x)
            target = matrix @ rng.uniform(-.5, .5, matrix.shape[1])
            with patch.object(np.linalg, "lstsq", wraps=np.linalg.lstsq) as ls:
                answer = models.calibrate(p, arm, x, target, q)
            self.assertEqual(ls.call_count, 1)
            np.testing.assert_array_equal(p, before)
            internal = [j for j in range(len(p)) if j not in models.output_indices(arm)]
            np.testing.assert_array_equal(answer[internal], p[internal])
            np.testing.assert_allclose(models.predict(answer, arm, x), target, rtol=2e-8, atol=2e-8)
        clipped = models.calibrate(np.zeros(2), models.candidate_bank()[0], x, 1000. + 1000. * x, q)
        np.testing.assert_allclose(clipped, [19.999, 19.999], rtol=0., atol=1e-12)

    def test_normalization_folding_and_minimal_frozen_head_deployment(self):
        rng, x = np.random.default_rng(371014), np.linspace(-3.7, 3.7, 71)
        head = np.array([1.3, -.2, .1, 1., .42, .09, -.11])
        mu, sd = .37, 1.8
        for arm in models.candidate_bank():
            p = models.random_parameters(arm, rng, 20.)
            out = models.output_indices(arm)
            p[out] = rng.uniform(-.6, .6, len(out))
            old = p.copy()
            raw = models.denormalize(p, arm, mu, sd)
            np.testing.assert_array_equal(p, old)
            z = mu + sd * models.predict(p, arm, x)
            np.testing.assert_allclose(models.predict(raw, arm, x), z, rtol=5e-14, atol=5e-14)
            internal = [j for j in range(len(p)) if j not in out]
            np.testing.assert_array_equal(raw[internal], p[internal])
            bundle = models.student_bundle(arm, raw, head)
            self.assertEqual(set(bundle), {"schema", "kind", "graph", "p", "head"})
            self.assertEqual(set(bundle["graph"]), {"top", "acts"})
            np.testing.assert_array_equal(bundle["head"], head)
            expected = z + head[4] * np.tanh(head[0] * z + head[1] * x + head[2]) + head[5] * x + head[6]
            np.testing.assert_allclose(models.deploy_predict(bundle, x), expected, rtol=5e-14, atol=5e-14)
            self.assertEqual(models.deployment_sizes(bundle),
                             dict(scalar_count=arm["slots"] + 7,
                                  coefficient_bytes=8 * (arm["slots"] + 7),
                                  json_bytes=len(json.dumps(bundle, sort_keys=True, separators=(",", ":"),
                                                            allow_nan=False).encode("utf-8"))))
        teacher = dict(schema=1, kind="teacher", acts=list(models.ACTIVATIONS) * 4,
                       p=rng.uniform(-.5, .5, 50).tolist(), head=head.tolist())
        block = models.predict(teacher["p"], dict(top="parallel", acts=teacher["acts"]), x)
        expected = block + head[4] * np.tanh(head[0] * block + head[1] * x + head[2]) + head[5] * x + head[6]
        np.testing.assert_array_equal(models.deploy_predict(teacher, x), expected)
        self.assertEqual(models.deployment_sizes(teacher)["scalar_count"], 57)
        self.assertEqual(models.deployment_sizes(teacher)["coefficient_bytes"], 456)

    def test_selection_feasibility_size_risk_and_stable_ties(self):
        q = fixture_config()
        records = [dict(slots=2, val=[.011, .01], initial_val=[.001, .005]),
                   dict(slots=5, val=[.009, .04], initial_val=[.04, .1]),
                   dict(slots=8, val=[.001, .005], initial_val=[.001, .005]),
                   dict(slots=5, val=[.008, .04], initial_val=[.04, .1]),
                   dict(slots=5, val=[.008, .04], initial_val=[.04, .1])]
        self.assertEqual(models.select(records, q), 3)
        self.assertEqual(models.select(records, q, stage="fixed"), 0)
        fallback = [dict(slots=2, val=[.04, .2]), dict(slots=8, val=[.02, .1]),
                    dict(slots=5, val=[.02, .1]), dict(slots=5, val=[.02, .1])]
        self.assertEqual(models.select(fallback, q), 2)
        at_threshold = [dict(slots=5, val=[.01, .05]), dict(slots=8, val=[0., 0.])]
        self.assertEqual(models.select(at_threshold, q), 0)


class FitterIsolationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.q = fixture_config()
        cls.obs = fixture_observations()
        cls.development = fixture_development()
        cls.library = fitter.build_library(cls.development, cls.q)

    def assert_same_optimization(self, a, b):
        self.assertEqual(len(a["records"]), len(b["records"]))
        fields = ("arm", "graph_id", "start", "donor_id", "bank_index", "slots", "p0", "p",
                  "initial_train", "train", "nfev", "njev", "residual_calls", "jacobian_calls", "status")
        for old, new in zip(a["records"], b["records"]):
            for field in fields:
                self.assertEqual(old[field], new[field], (old["arm"], old["graph_id"], field))

    def altered_validation(self):
        other = copy.deepcopy(self.obs)
        other["xv"] = -other["xv"] + .113
        other["yv"] = 3.7 - 2.1 * other["yv"]
        return other

    def test_development_validation_cannot_change_fit_trajectory(self):
        before = copy.deepcopy(self.obs)
        a = fitter.fit_development(self.obs, self.q)
        b = fitter.fit_development(self.altered_validation(), self.q)
        self.assert_same_optimization(a, b)
        self.assertEqual(len(a["records"]), 115)
        self.assertEqual(a["cost"]["ls_calls"], 115)
        self.assertEqual(a["cost"]["nonlinear_fits"], 114)
        self.assertEqual(a["cost"]["affine_fits"], 1)
        for key in ("x", "y", "xv", "yv"):
            np.testing.assert_array_equal(self.obs[key], before[key])
        for gid, index in a["by_graph"].items():
            candidates = [i for i, r in enumerate(a["records"]) if r["graph_id"] == int(gid)]
            risks = lambda i: (max(a["records"][i]["val"][0] / .01, a["records"][i]["val"][1] / .05), i)
            self.assertEqual(index, min(candidates, key=risks))
        self.assertTrue(any(r["val"] != s["val"] for r, s in zip(a["records"], b["records"])))
        json.dumps(a, allow_nan=False)

    def test_library_keeps_all_donors_preserves_marginals_and_raw_coefficients(self):
        before = copy.deepcopy(self.development)
        self.assertEqual(fitter.build_library(self.development, self.q), self.library)
        self.assertEqual(self.development, before)
        self.assertEqual(len(self.library["donor_ids"]), 32)
        self.assertIn("artificial-donor-31", self.library["donor_ids"])
        self.assertEqual(len(self.library["graphs"]), 39)
        without_hash = {k: v for k, v in self.library.items() if k != "sha256"}
        self.assertEqual(self.library["sha256"], hashlib.sha256(json.dumps(
            without_hash, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest())
        x = np.linspace(-2.3, 2.3, 13)
        for entry in self.library["graphs"]:
            arm = entry["model"]
            warm = np.asarray([w["p"] for w in entry["warm"]])
            scrambled = np.asarray([w["p"] for w in entry["scrambled"]])
            self.assertEqual([w["donor_id"] for w in entry["warm"]], self.library["donor_ids"])
            for column in entry["internal_indices"]:
                order = entry["column_permutations"][str(column)]
                self.assertEqual(sorted(order), list(range(32)))
                expected = independent_rng(self.q["scramble_seed"], "scramble", arm["id"], column).permutation(32)
                np.testing.assert_array_equal(order, expected)
                np.testing.assert_array_equal(scrambled[:, column], warm[order, column])
                np.testing.assert_array_equal(np.sort(scrambled[:, column]), np.sort(warm[:, column]))
            np.testing.assert_array_equal(scrambled[:, entry["output_indices"]], 0.)
            for source, w in zip(self.development, entry["warm"]):
                self.assertEqual(w["source_record_index"], source["by_graph"][str(arm["id"])])
                np.testing.assert_allclose(models.predict(w["p_raw"], arm, x),
                                           source["mu"] + source["sd"] * models.predict(w["p"], arm, x),
                                           rtol=5e-14, atol=5e-14)

    def test_confirmation_validation_isolation_complete_banks_and_cost_counts(self):
        before = copy.deepcopy(self.library)
        a = fitter.fit_confirmation(self.obs, self.library, self.q)
        b = fitter.fit_confirmation(self.altered_validation(), self.library, self.q)
        self.assert_same_optimization(a, b)
        self.assertEqual(self.library, before)
        self.assertEqual(len(a["records"]), 231)
        self.assertEqual(len(a["initialization_banks"]), 117)
        self.assertEqual(set(a["selections"]), {f"{arm}_{stage}" for arm in self.q["arms"] for stage in ("fit", "fixed")})
        for left, right in zip(a["initialization_banks"], b["initialization_banks"]):
            for key in ("arm", "graph_id", "candidates", "ranking", "selected_bank_indices", "ls_calls"):
                self.assertEqual(left[key], right[key], (left["arm"], left["graph_id"], key))
            count = 1 if left["graph_id"] == 0 else 32
            self.assertEqual(len(left["candidates"]), count)
            candidates = left["candidates"]
            rank = sorted(range(count), key=lambda j: (candidates[j]["train_mse"], j))
            self.assertEqual(left["ranking"], rank)
            self.assertEqual(left["selected_bank_indices"], rank[:1 if count == 1 else 2])
            arm = models.candidate_bank()[left["graph_id"]]
            for candidate in candidates:
                delta = models.predict(candidate["p0"], arm, self.obs["x"]) - self.obs["y"]
                self.assertEqual(candidate["train_mse"], float(np.mean(delta * delta)))
            chosen_records = [r for r in a["records"] if r["arm"] == left["arm"] and r["graph_id"] == left["graph_id"]]
            self.assertEqual([r["bank_index"] for r in chosen_records], left["selected_bank_indices"])
            for record in chosen_records:
                self.assertEqual(record["p0"], candidates[record["bank_index"]]["p0"])
        for arm in self.q["arms"]:
            cost = a["cost"][arm]
            records = [r for r in a["records"] if r["arm"] == arm]
            self.assertEqual(cost["ls_calls"], 1217)
            self.assertEqual(cost["bank_candidates"], 1217)
            self.assertEqual(cost["nonlinear_fits"], 76)
            self.assertEqual(cost["affine_fits"], 1)
            self.assertEqual(sum(cost["status_counts"].values()), 77)
            for field in ("nfev", "njev", "residual_calls", "jacobian_calls"):
                self.assertEqual(cost[field], sum(r[field] for r in records))
            self.assertEqual(cost["nfev"], cost["residual_calls"])
            self.assertEqual(cost["njev"], cost["jacobian_calls"])
            self.assertGreaterEqual(cost["cpu_seconds"], cost["bank_cpu_seconds"] + cost["nonlinear_cpu_seconds"] + cost["affine_cpu_seconds"])
            for stage in ("fit", "fixed"):
                global_index = a["selections"][f"{arm}_{stage}"]
                self.assertEqual(a["records"][global_index], records[models.select(records, self.q, stage)])
        # Independently regenerate every cold initial vector using its specified stream.
        for bank in a["initialization_banks"]:
            if bank["arm"] != "cold" or bank["graph_id"] == 0:
                continue
            arm = models.candidate_bank()[bank["graph_id"]]
            rng = independent_rng(self.obs["fit_seed"], "confirmation", "cold", bank["graph_id"])
            for candidate in bank["candidates"]:
                expected = models.calibrate(models.random_parameters(arm, rng, 20.), arm,
                                            self.obs["x"], self.obs["y"], self.q)
                np.testing.assert_array_equal(candidate["p0"], expected)
        json.dumps(a, allow_nan=False)

    def test_metadata_and_reused_donor_are_rejected(self):
        bad_obs = dict(self.obs, family="not-permitted")
        with self.assertRaises(ValueError):
            fitter.fit_development(bad_obs, self.q)
        with self.assertRaises(ValueError):
            fitter.fit_development(self.obs, dict(self.q, teacher={}))
        reused = dict(self.obs, id=self.library["donor_ids"][0])
        with self.assertRaises(ValueError):
            fitter.fit_confirmation(reused, self.library, self.q)
        corrupt = copy.deepcopy(self.library)
        corrupt["graphs"][1]["warm"][0]["p"][0] += .01
        with self.assertRaises(ValueError):
            fitter.fit_confirmation(self.obs, corrupt, self.q)


if __name__ == "__main__":
    unittest.main()
