"""Small, explicit NumPy models for the first function-approximation pilot.

Every model has one scalar input, one hidden layer, and one scalar linear
output. All hidden input weights, hidden biases, output weights and the output
bias are trained. Runs are batched on the leading array axis; losses and Adam
states are independent between runs. Inputs and targets are dimensionless.

The named recipes are experimental recipes, not implementations of full
architectures from the literature. In particular, the sine recipes are not
called SIREN. The ``tanh_xavier`` arm uses Xavier-normal scaling for both
layers; the mixed arms use explicitly defined custom scales instead.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np


TANH = 0
RELU = 1
SINE = 2
RECIPES = (
    "relu_he",
    "tanh_xavier",
    "sine_low",
    "sine_high",
    "mixed_fixed",
    "sine_spectral",
    "mixed_spectral",
    "relu_knots",
)
PARAMETER_NAMES = ("w", "b", "c", "d")
Parameters = dict[str, np.ndarray]


def copy_parameters(params: Mapping[str, np.ndarray]) -> Parameters:
    """Return independent float64 copies of the four parameter arrays."""
    return {name: np.array(params[name], dtype=np.float64, copy=True)
            for name in PARAMETER_NAMES}


def _validate_inputs(x: np.ndarray, y: np.ndarray | None = None) -> tuple:
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 1 or not x.size or not np.all(np.isfinite(x)):
        raise ValueError("x must be a nonempty finite one-dimensional array")
    if y is None:
        return (x,)
    y = np.asarray(y, dtype=np.float64)
    if y.shape != x.shape or not np.all(np.isfinite(y)):
        raise ValueError("y must be finite and have the same shape as x")
    return x, y


def _validate_model(params: Mapping[str, np.ndarray], codes: np.ndarray) -> None:
    if set(params) != set(PARAMETER_NAMES):
        raise ValueError("params must contain exactly w, b, c, d")
    shape = params["w"].shape
    if len(shape) != 2 or min(shape) < 1:
        raise ValueError("w must have shape (runs, width) with positive dimensions")
    if any(params[name].shape != shape for name in ("b", "c")):
        raise ValueError("w, b and c shapes must match")
    if params["d"].shape != (shape[0],):
        raise ValueError("d must have one entry per run")
    if codes.shape != shape or not np.all(np.isin(codes, (TANH, RELU, SINE))):
        raise ValueError("activation_codes must match w and contain 0, 1 or 2")
    if any(not np.all(np.isfinite(params[name])) for name in PARAMETER_NAMES):
        raise ValueError("model parameters must be finite")


def _spectrum_arrays(spectrum: tuple[np.ndarray, np.ndarray] | None) -> tuple:
    if spectrum is None:
        return np.array([np.pi]), np.array([1.0])
    frequencies, probabilities = (np.asarray(a, dtype=np.float64) for a in spectrum)
    if (frequencies.ndim != 1 or not frequencies.size
            or probabilities.shape != frequencies.shape
            or not np.all(np.isfinite(frequencies))
            or not np.all(np.isfinite(probabilities))
            or np.any(frequencies <= 0) or np.any(probabilities < 0)
            or probabilities.sum() <= 0):
        raise ValueError("spectrum requires positive angular frequencies and nonnegative mass")
    return frequencies, probabilities / probabilities.sum()


def initialize(
    recipe_names: Sequence[str],
    seeds: Sequence[int],
    width: int,
    x_train: np.ndarray,
    spectrum: tuple[np.ndarray, np.ndarray] | None = None,
) -> tuple[Parameters, np.ndarray]:
    """Initialize independent runs, preserving paired random draws across arms.

    ``recipe_names`` and ``seeds`` each contain one entry per run. Repeating a
    seed for different recipes reuses the same base Gaussian input weights,
    output-weight draws, phase draws, and knot indices. Separate SeedSequence
    child streams prevent recipe-specific sampling from changing base draws.
    Xavier scales both input and output Gaussian draws by sqrt(2/(width+1));
    other arms scale output weights by 1/sqrt(width). Hidden ReLU-He input
    weights use sqrt(2), custom tanh units in mixtures use one, and the sine
    scales are pi, 8*pi or 4*pi for low, high or fixed mixtures respectively.

    ``spectrum`` contains positive angular frequencies (radians per normalized
    input coordinate) and corresponding nonnegative probabilities, computed
    by the caller from training data only. Missing spectrum uses the single
    frequency pi. Spectral weights sample a signed frequency and add Gaussian
    jitter with standard deviation 0.05*pi. Knot locations are drawn uniformly
    from the supplied training coordinates, with replacement.
    """
    recipe_names = tuple(recipe_names)
    seeds = tuple(seeds)
    if not recipe_names or len(recipe_names) != len(seeds):
        raise ValueError("one seed is required for each nonempty recipe entry")
    if isinstance(width, bool) or not isinstance(width, (int, np.integer)) or width < 1:
        raise ValueError("width must be a positive integer")
    if any(name not in RECIPES for name in recipe_names):
        raise ValueError("unknown initialization recipe")
    if width % 2 and any(name.startswith("mixed_") for name in recipe_names):
        raise ValueError("mixed recipes require an even width")
    if any(isinstance(seed, bool) or not isinstance(seed, (int, np.integer))
           or seed < 0 for seed in seeds):
        raise ValueError("seeds must be nonnegative integers")
    (x_train,) = _validate_inputs(x_train)
    frequencies, probabilities = _spectrum_arrays(spectrum)
    runs = len(recipe_names)
    params = {name: np.zeros((runs, width), dtype=np.float64)
              for name in ("w", "b", "c")}
    params["d"] = np.zeros(runs, dtype=np.float64)
    codes = np.full((runs, width), TANH, dtype=np.int8)

    for run, (recipe, seed) in enumerate(zip(recipe_names, seeds)):
        streams = [np.random.default_rng(s) for s in np.random.SeedSequence(int(seed)).spawn(5)]
        base_w = streams[0].standard_normal(width)
        base_c = streams[1].standard_normal(width)
        params["c"][run] = base_c / np.sqrt(width)
        phases = streams[2].uniform(-np.pi, np.pi, width)
        knots = streams[3].choice(x_train, size=width, replace=True)
        selected = streams[4].choice(frequencies, size=width, p=probabilities)
        signs = np.where(base_w >= 0, 1.0, -1.0)
        spectral_w = signs * selected + 0.05 * np.pi * streams[4].standard_normal(width)
        params["w"][run] = base_w

        if recipe == "relu_he":
            codes[run] = RELU
            params["w"][run] = np.sqrt(2.0) * base_w
        elif recipe == "tanh_xavier":
            scale = np.sqrt(2.0 / (width + 1))
            params["w"][run] = scale * base_w
            params["c"][run] = scale * base_c
        elif recipe in ("sine_low", "sine_high", "sine_spectral"):
            codes[run] = SINE
            params["b"][run] = phases
            if recipe == "sine_spectral":
                params["w"][run] = spectral_w
            else:
                scale = np.pi if recipe == "sine_low" else 8.0 * np.pi
                params["w"][run] = scale * base_w
        elif recipe in ("mixed_fixed", "mixed_spectral"):
            half = width // 2
            codes[run, :half] = SINE
            params["b"][run, :half] = phases[:half]
            params["w"][run, :half] = (
                4.0 * np.pi * base_w[:half] if recipe == "mixed_fixed"
                else spectral_w[:half]
            )
        elif recipe == "relu_knots":
            codes[run] = RELU
            params["w"][run] = np.sqrt(2.0) * signs
            params["b"][run] = -params["w"][run] * knots
    return params, codes


def _activation(z: np.ndarray, codes: np.ndarray, *, derivative: bool = False):
    mask = codes[:, None, :]
    tanh = np.tanh(z)
    values = np.where(mask == TANH, tanh,
                      np.where(mask == RELU, np.maximum(z, 0.0), np.sin(z)))
    if not derivative:
        return values
    slopes = np.where(mask == TANH, 1.0 - tanh * tanh,
                      np.where(mask == RELU, (z > 0.0).astype(np.float64), np.cos(z)))
    return values, slopes


def _forward_unchecked(params: Mapping[str, np.ndarray], codes: np.ndarray,
                       x: np.ndarray) -> np.ndarray:
    z = params["w"][:, None, :] * x[None, :, None] + params["b"][:, None, :]
    hidden = _activation(z, codes)
    return np.einsum("rnm,rm->rn", hidden, params["c"], optimize=False) + params["d"][:, None]


def forward(params: Mapping[str, np.ndarray], activation_codes: np.ndarray,
            x: np.ndarray) -> np.ndarray:
    """Predict at one-dimensional coordinates; return shape (runs, points)."""
    (x,) = _validate_inputs(x)
    codes = np.asarray(activation_codes)
    _validate_model(params, codes)
    return _forward_unchecked(params, codes, x)


def _loss_and_gradients_unchecked(params: Mapping[str, np.ndarray], codes: np.ndarray,
                                  x: np.ndarray, y: np.ndarray) -> tuple:
    z = params["w"][:, None, :] * x[None, :, None] + params["b"][:, None, :]
    hidden, slopes = _activation(z, codes, derivative=True)
    predictions = np.einsum("rnm,rm->rn", hidden, params["c"], optimize=False) + params["d"][:, None]
    residual = predictions - y[None, :]
    losses = np.mean(residual * residual, axis=1)
    output_grad = (2.0 / x.size) * residual
    hidden_grad = output_grad[:, :, None] * params["c"][:, None, :] * slopes
    gradients = {
        "w": np.einsum("rnm,n->rm", hidden_grad, x, optimize=False),
        "b": hidden_grad.sum(axis=1),
        "c": np.einsum("rn,rnm->rm", output_grad, hidden, optimize=False),
        "d": output_grad.sum(axis=1),
    }
    return losses, gradients


def loss_and_gradients(params: Mapping[str, np.ndarray], activation_codes: np.ndarray,
                       x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, Parameters]:
    """Compute each run's mean squared error and its independent gradients.

    The derivative convention for ReLU exactly at zero is zero. Losses are
    averaged over points, never over runs, so changing the number of batched
    runs cannot alter a single run's update.
    """
    x, y = _validate_inputs(x, y)
    codes = np.asarray(activation_codes)
    _validate_model(params, codes)
    return _loss_and_gradients_unchecked(params, codes, x, y)


@dataclass
class AdamState:
    """Per-parameter moment arrays; one shared integer iteration counter."""

    first: Parameters
    second: Parameters
    step: int = 0

    @classmethod
    def zeros(cls, params: Mapping[str, np.ndarray]) -> "AdamState":
        return cls({name: np.zeros_like(params[name], dtype=np.float64)
                    for name in PARAMETER_NAMES},
                   {name: np.zeros_like(params[name], dtype=np.float64)
                    for name in PARAMETER_NAMES})


def adam_update(params: Parameters, gradients: Mapping[str, np.ndarray], state: AdamState,
                *, learning_rate: float = 0.01, beta1: float = 0.9,
                beta2: float = 0.999, epsilon: float = 1e-8) -> None:
    """Apply bias-corrected Adam in place, with epsilon outside the square root.

    ``params`` and ``state`` are modified. The training entry point copies its
    input parameters before using this low-level routine. No weight decay,
    gradient clipping, momentum resets, or early stopping is applied.
    """
    if (not np.isfinite(learning_rate) or learning_rate <= 0
            or not 0 <= beta1 < 1 or not 0 <= beta2 < 1
            or not np.isfinite(epsilon) or epsilon <= 0):
        raise ValueError("invalid Adam hyperparameters")
    state.step += 1
    for name in PARAMETER_NAMES:
        gradient = gradients[name]
        state.first[name] *= beta1
        state.first[name] += (1.0 - beta1) * gradient
        state.second[name] *= beta2
        state.second[name] += (1.0 - beta2) * gradient * gradient
        first_hat = state.first[name] / (1.0 - beta1 ** state.step)
        second_hat = state.second[name] / (1.0 - beta2 ** state.step)
        params[name] -= learning_rate * first_hat / (np.sqrt(second_hat) + epsilon)


@dataclass
class TrainingResult:
    """Training output, with complete loss history including initialization."""

    initial_params: Parameters
    final_params: Parameters
    losses: np.ndarray
    checkpoint_steps: np.ndarray
    checkpoint_params: dict[int, Parameters]


def train(params: Mapping[str, np.ndarray], activation_codes: np.ndarray,
          x_train: np.ndarray, y_train: np.ndarray, *, steps: int = 300,
          learning_rate: float = 0.01,
          checkpoints: Sequence[int] | None = None) -> TrainingResult:
    """Train using training data only, without mutating caller-owned arrays.

    ``losses[t, r]`` is run r's full training MSE after exactly t updates.
    Checkpoints default to initialization and the final step. Requested
    checkpoints must be integers in the inclusive interval from zero to steps.
    All updates use full-batch Adam with beta1=.9, beta2=.999 and epsilon=1e-8.
    Nonfinite losses or gradients raise FloatingPointError; they are never
    silently dropped from the comparison.
    """
    if isinstance(steps, bool) or not isinstance(steps, (int, np.integer)) or steps < 0:
        raise ValueError("steps must be a nonnegative integer")
    if not np.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("learning_rate must be finite and positive")
    x_train, y_train = _validate_inputs(x_train, y_train)
    codes = np.asarray(activation_codes)
    initial = copy_parameters(params)
    _validate_model(initial, codes)
    current = copy_parameters(initial)
    requested = (0, steps) if checkpoints is None else tuple(checkpoints)
    if any(isinstance(s, bool) or not isinstance(s, (int, np.integer))
           or s < 0 or s > steps for s in requested):
        raise ValueError("checkpoints must be integer updates between zero and steps")
    requested = sorted(set(int(s) for s in requested))
    snapshots = {}
    losses = np.empty((steps + 1, current["d"].size), dtype=np.float64)
    state = AdamState.zeros(current)
    for step in range(steps + 1):
        values, gradients = _loss_and_gradients_unchecked(current, codes, x_train, y_train)
        if not np.all(np.isfinite(values)) or any(
                not np.all(np.isfinite(gradients[name])) for name in PARAMETER_NAMES):
            raise FloatingPointError(f"nonfinite loss or gradient after {step} updates")
        losses[step] = values
        if step in requested:
            snapshots[step] = copy_parameters(current)
        if step < steps:
            adam_update(current, gradients, state, learning_rate=learning_rate)
    return TrainingResult(initial, current, losses,
                          np.asarray(requested, dtype=np.int64), snapshots)
