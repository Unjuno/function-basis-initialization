"""Independent numerical and isolation checks for the model implementation."""

import unittest

import numpy as np

from fbi.model import (
    AdamState, PARAMETER_NAMES, RECIPES, RELU, SINE, TANH,
    adam_update, copy_parameters, forward, initialize,
    loss_and_gradients, train,
)


class ModelTests(unittest.TestCase):
    def setUp(self):
        self.x = np.array([-0.93, -0.44, 0.17, 0.82], dtype=np.float64)
        self.y = np.array([0.4, -0.8, 0.1, 0.6], dtype=np.float64)

    def test_known_forward_fixture(self):
        params = {
            "w": np.array([[2., 1., 1.]]),
            "b": np.array([[1., 0., 0.]]),
            "c": np.array([[3., 4., 5.]]),
            "d": np.array([0.25]),
        }
        prediction = forward(params, np.array([[RELU, TANH, SINE]]), np.array([0.]))
        np.testing.assert_allclose(prediction, [[3.25]], rtol=0, atol=0)

    def test_all_parameter_gradients_against_finite_differences(self):
        params = {
            "w": np.array([[.73, -.52, 1.17], [-.41, .67, .94]]),
            "b": np.array([[.31, .23, -.11], [.36, -.19, .29]]),
            "c": np.array([[.64, -.83, .41], [-.51, .76, -.28]]),
            "d": np.array([.12, -.23]),
        }
        codes = np.array([[TANH, RELU, SINE], [RELU, SINE, TANH]])
        _, gradients = loss_and_gradients(params, codes, self.x, self.y)
        epsilon = 1e-6
        for name in PARAMETER_NAMES:
            for index in np.ndindex(params[name].shape):
                plus, minus = copy_parameters(params), copy_parameters(params)
                plus[name][index] += epsilon
                minus[name][index] -= epsilon
                run = index[0]
                # The numerical objective uses only forward(), not analytical
                # loss_and_gradients(), providing a separate loss computation.
                upper = np.mean((forward(plus, codes, self.x)[run] - self.y) ** 2)
                lower = np.mean((forward(minus, codes, self.x)[run] - self.y) ** 2)
                numerical = (upper - lower) / (2 * epsilon)
                self.assertAlmostEqual(gradients[name][index], numerical, places=7,
                                       msg=f"{name}{index}")

    def test_adam_two_updates_match_scalar_reference(self):
        params = {"w": np.array([[.5]]), "b": np.array([[.2]]),
                  "c": np.array([[-.4]]), "d": np.array([.1])}
        original = copy_parameters(params)
        state = AdamState.zeros(params)
        for step, value in enumerate((2., -.5), start=1):
            gradients = {k: np.full_like(v, value) for k, v in params.items()}
            adam_update(params, gradients, state)
            if step == 1:
                expected_m, expected_v = .1 * 2., .001 * 4.
                displacement = .01 * 2. / (2. + 1e-8)
            else:
                expected_m = .9 * (.1 * 2.) + .1 * (-.5)
                expected_v = .999 * (.001 * 4.) + .001 * .25
                displacement += .01 * (expected_m / (1 - .9 ** 2)) / (
                    np.sqrt(expected_v / (1 - .999 ** 2)) + 1e-8)
            self.assertEqual(state.step, step)
            for name in PARAMETER_NAMES:
                np.testing.assert_allclose(state.first[name], expected_m, atol=1e-14)
                np.testing.assert_allclose(state.second[name], expected_v, atol=1e-14)
                np.testing.assert_allclose(params[name], original[name] - displacement,
                                           rtol=1e-13, atol=1e-14)

    def test_recipe_pairing_and_determinism(self):
        spectrum = (np.array([np.pi, 3 * np.pi]), np.array([.2, .8]))
        params, codes = initialize(RECIPES, [101] * len(RECIPES), 32, self.x, spectrum)
        repeated, repeated_codes = initialize(RECIPES, [101] * len(RECIPES), 32,
                                             self.x, spectrum)
        np.testing.assert_array_equal(codes, repeated_codes)
        for name in PARAMETER_NAMES:
            np.testing.assert_array_equal(params[name], repeated[name])
        for run in range(1, len(RECIPES)):
            if RECIPES[run] != "tanh_xavier":
                np.testing.assert_array_equal(params["c"][0], params["c"][run])
        streams = [np.random.default_rng(s) for s in np.random.SeedSequence(101).spawn(5)]
        base_w = streams[0].standard_normal(32)
        base_c = streams[1].standard_normal(32)
        xavier = RECIPES.index("tanh_xavier")
        np.testing.assert_array_equal(params["w"][xavier], np.sqrt(2 / 33) * base_w)
        np.testing.assert_array_equal(params["c"][xavier], np.sqrt(2 / 33) * base_c)
        he = RECIPES.index("relu_he")
        np.testing.assert_array_equal(params["w"][he], np.sqrt(2) * base_w)
        np.testing.assert_array_equal(params["c"][he], base_c / np.sqrt(32))
        for recipe in ("mixed_fixed", "mixed_spectral"):
            run = RECIPES.index(recipe)
            self.assertEqual(np.count_nonzero(codes[run] == SINE), 16)
            self.assertEqual(np.count_nonzero(codes[run] == TANH), 16)
        low, high = RECIPES.index("sine_low"), RECIPES.index("sine_high")
        np.testing.assert_allclose(params["w"][high], 8 * params["w"][low])
        self.assertEqual(sum(params[k][0].size for k in PARAMETER_NAMES), 97)

    def test_relu_knots_fall_on_training_coordinates(self):
        params, _ = initialize(["relu_knots"], [81], 32, self.x)
        knots = -params["b"][0] / params["w"][0]
        self.assertTrue(all(np.min(np.abs(self.x - knot)) < 1e-14 for knot in knots))

    def test_training_preserves_inputs_snapshots_and_reduces_loss(self):
        x = np.linspace(-1, 1, 25)
        y = .4 * x + .1
        params, codes = initialize(["tanh_xavier", "sine_low"], [16, 16], 16, x)
        original = copy_parameters(params)
        result = train(params, codes, x, y, steps=80, checkpoints=[0, 20, 80])
        self.assertEqual(result.losses.shape, (81, 2))
        self.assertTrue(np.all(np.isfinite(result.losses)))
        self.assertTrue(np.all(result.losses[-1] < .1 * result.losses[0]))
        for name in PARAMETER_NAMES:
            np.testing.assert_array_equal(params[name], original[name])
            np.testing.assert_array_equal(result.initial_params[name], original[name])
            np.testing.assert_array_equal(result.checkpoint_params[0][name], original[name])
            self.assertFalse(np.shares_memory(result.final_params[name], params[name]))
            self.assertFalse(np.shares_memory(result.checkpoint_params[80][name],
                                              result.final_params[name]))
        final_loss = np.mean((forward(result.final_params, codes, x) - y) ** 2, axis=1)
        np.testing.assert_allclose(result.losses[-1], final_loss, rtol=0, atol=0)

    def test_batched_training_matches_separate_runs(self):
        params, codes = initialize(["tanh_xavier", "mixed_fixed"], [52, 91], 8, self.x)
        batch = train(params, codes, self.x, self.y, steps=7)
        for run in range(2):
            one = {name: array[run:run + 1] for name, array in params.items()}
            separate = train(one, codes[run:run + 1], self.x, self.y, steps=7)
            np.testing.assert_allclose(batch.losses[:, run], separate.losses[:, 0],
                                       rtol=1e-13, atol=1e-14)
            for name in PARAMETER_NAMES:
                np.testing.assert_allclose(batch.final_params[name][run],
                                           separate.final_params[name][0],
                                           rtol=1e-13, atol=1e-14)

    def test_one_point_and_zero_updates(self):
        x, y = np.array([.2]), np.array([.4])
        params, codes = initialize(["relu_he"], [4], 4, x)
        result = train(params, codes, x, y, steps=0)
        self.assertEqual(forward(params, codes, x).shape, (1, 1))
        self.assertEqual(result.losses.shape, (1, 1))
        np.testing.assert_array_equal(result.checkpoint_steps, [0])

    def test_invalid_data_and_configuration_fail_explicitly(self):
        with self.assertRaises(ValueError):
            initialize(["mixed_fixed"], [1], 3, self.x)
        with self.assertRaises(ValueError):
            initialize(["sine_spectral"], [1], 4, self.x,
                       (np.array([1.]), np.array([0.])))
        params, codes = initialize(["relu_he"], [1], 4, self.x)
        with self.assertRaises(ValueError):
            train(params, codes, self.x, self.y, steps=-1)
        with self.assertRaises(ValueError):
            train(params, codes, self.x, self.y, checkpoints=[301])
        with self.assertRaises(ValueError):
            forward(params, codes, np.array([np.nan]))


if __name__ == "__main__":
    unittest.main()
