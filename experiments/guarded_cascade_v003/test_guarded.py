"""Essential numerical, isolation, and finite-sample decision checks."""
import copy
import unittest

import numpy as np
from threadpoolctl import threadpool_limits

import nested_init as b
import run as experiment


SMOKE_SEED = 202612090799


class GuardedTests(unittest.TestCase):
    def test_analytic_jacobian_and_insertion_derivative(self):
        with threadpool_limits(limits=1, user_api="blas"):
            result = b.checks()
        self.assertEqual(result["jacobian_cases"], 36)
        self.assertLess(result["jacobian_max_abs"], 1e-7)
        self.assertLess(result["insertion_max_abs"], 1e-7)

    def test_observation_and_evaluation_positions_disjoint(self):
        for condition in ("clean", "noise", "perturbed"):
            for index in (0, 1):
                t = experiment.task(condition, index, root_seed=SMOKE_SEED)
                d = experiment.observations(t)
                ev = experiment.evaluation_data(t, d)
                self.assertEqual(len(d["x"]), 96)
                for v in d["validation"].values():
                    self.assertEqual(len(v["x"]), 96)
                    for z in ev.values():
                        self.assertFalse(np.intersect1d(v["x"], z["x"]).size)
                mixed = d["validation"]["mixed"]["x"]
                self.assertEqual(np.count_nonzero(mixed < -2), 8)
                self.assertEqual(np.count_nonzero(mixed > 2), 8)
                self.assertEqual(np.count_nonzero((mixed > -2) & (mixed < 2)), 80)
                self.assertEqual(len(np.unique(np.r_[d["x"], d["validation"]["interior"]["x"], mixed])), 288)

    def test_validation_labels_cannot_change_fit_candidates(self):
        t = experiment.task("clean", 4, root_seed=SMOKE_SEED)
        d = experiment.observations(t)
        original = dict(x=d["x"], y=d["y"], xv=d["validation"]["interior"]["x"],
                        yv=d["validation"]["interior"]["y"])
        changed = {**original, "xv": original["xv"] + .123,
                   "yv": np.arange(96, dtype=float) + 99.}
        with threadpool_limits(limits=1, user_api="blas"):
            for arm in ("direct", "staged_random"):
                a = b.run_arm(arm, t["identity"], original)
                c = b.run_arm(arm, t["identity"], changed)
                self.assertEqual(a["initialization"], c["initialization"])
                for f, g in zip(a["fits"], c["fits"]):
                    for key in ("p0", "p", "candidate_id", "parent", "nfev", "njev", "train"):
                        self.assertEqual(f[key], g[key], (arm, key))

    def test_mixed_selection_ignores_legacy_validation_and_selected_field(self):
        x = np.linspace(-3.9, 3.9, 96)
        p0 = [1., .2, 1., .1, .3, 1., -.1, .4, 1., .2, .1]
        p1 = [2., -.3, 1.2, .5, .7, 1.5, .5, .2, .5, -.1, -.2]
        arm = dict(selected=1, fits=[dict(id=0, depth=3, p=p0, val=[99, 99]),
                                     dict(id=1, depth=3, p=p1, val=[0, 0])])
        data = dict(x=x, y=b.predict(p0, x))
        a = experiment.select_for_layout(arm, data, data)
        altered = copy.deepcopy(arm)
        altered["selected"] = 0
        altered["fits"][0]["val"] = [0, 0]
        altered["fits"][1]["val"] = [99, 99]
        c = experiment.select_for_layout(altered, data, data)
        self.assertEqual(a["selected"], 0)
        self.assertEqual(c["selected"], 0)
        self.assertEqual(a["candidate_validation"], c["candidate_validation"])
        self.assertTrue(experiment.strict_accept(a))

    def test_gate_requires_both_training_and_validation(self):
        self.assertTrue(experiment.strict_accept(dict(train_risk=.2, validation_risk=.2)))
        self.assertFalse(experiment.strict_accept(dict(train_risk=.200001, validation_risk=0)))
        self.assertFalse(experiment.strict_accept(dict(train_risk=0, validation_risk=.200001)))

    def test_zero_harm_bound_is_not_zero(self):
        lo, hi = experiment.cp_interval(0, 96)
        self.assertEqual(lo, 0.)
        self.assertAlmostEqual(hi, 1 - .025 ** (1 / 96), places=14)
        self.assertGreater(hi, 0)


if __name__ == "__main__":
    unittest.main()
