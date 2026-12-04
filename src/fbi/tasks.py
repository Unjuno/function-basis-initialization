"""Synthetic tasks and descriptors with explicit observation boundaries."""
from __future__ import annotations

import numpy as np

FAMILIES = ("polynomial", "oscillatory", "localized", "kink", "mixed")
FEATURE_NAMES = (
    "log_slope_energy", "log_curvature_energy", "spectral_centroid",
    "high_frequency_mass", "fourth_moment", "endpoint_gap",
)


def make_manifest(config: dict) -> list[dict]:
    """Generate function identities independently of initialization seeds."""
    manifest = []
    for family in config["families"]:
        family_index = FAMILIES.index(family)
        for split, count, offset in (
            ("development", config["development_per_family"], 0),
            ("holdout", config["holdout_per_family"], 100),
        ):
            for index in range(count):
                identity = [config["task_seed"], family_index, index + offset]
                rng = np.random.default_rng(np.random.SeedSequence(identity))
                params = {
                    "polynomial": rng.normal(size=5).tolist(),
                    "frequencies": rng.uniform(0.5, 12.0, 3).tolist(),
                    "phases": rng.uniform(-np.pi, np.pi, 3).tolist(),
                    "amplitudes": rng.uniform(0.3, 1.0, 3).tolist(),
                    "centers": rng.uniform(-0.75, 0.75, 3).tolist(),
                    "widths": rng.uniform(0.05, 0.35, 3).tolist(),
                    "knots": rng.uniform(-0.75, 0.75, 3).tolist(),
                    "kink_weights": rng.normal(size=3).tolist(),
                }
                manifest.append({
                    "task_id": f"{family}-{split}-{index:02d}",
                    "family": family, "split": split, "identity": identity,
                    "parameters": params,
                })
    return manifest


def evaluate_function(task: dict, x: np.ndarray) -> np.ndarray:
    """Analytic generator; this function is never passed to a selector."""
    x = np.asarray(x, dtype=np.float64)
    p = task["parameters"]
    a = np.asarray(p["amplitudes"])
    phase = np.asarray(p["phases"])
    freq = np.asarray(p["frequencies"])
    centers, widths = np.asarray(p["centers"]), np.asarray(p["widths"])
    polynomial = np.polynomial.legendre.legval(x, p["polynomial"])
    oscillation = (a * np.sin(np.pi * x[:, None] * freq + phase)).sum(axis=1)
    bump = (a * np.exp(-0.5 * ((x[:, None] - centers) / widths) ** 2)).sum(axis=1)
    kink = (np.asarray(p["kink_weights"]) * np.abs(x[:, None] - p["knots"])).sum(axis=1)
    return {
        "polynomial": polynomial,
        "oscillatory": oscillation,
        "localized": bump,
        "kink": kink,
        "mixed": 0.5 * polynomial + oscillation + bump,
    }[task["family"]]


def task_data(task: dict, config: dict) -> dict:
    """Disjoint locations; normalization sees only training targets."""
    train_n, test_n = config["n_train"], config["n_test"]
    train_x = -1 + 2 * (np.arange(train_n) + 0.5) / train_n
    test_x = -1 + 2 * (np.arange(test_n) + 0.5) / test_n
    rng = np.random.default_rng(np.random.SeedSequence(task["identity"] + [991]))
    val_x = np.sort(rng.uniform(-1, 1, config["n_validation"]))
    if np.intersect1d(train_x, test_x).size:
        raise ValueError("train and test grids overlap; use an even grid-size ratio")
    raw_train = evaluate_function(task, train_x)
    mean, scale = float(raw_train.mean()), max(float(raw_train.std()), 1e-12)
    result = {"train_x": train_x, "validation_x": val_x, "test_x": test_x,
              "target_mean": mean, "target_scale": scale}
    for split in ("train", "validation", "test"):
        result[split + "_y"] = (evaluate_function(task, result[split + "_x"]) - mean) / scale
    return result


def describe_training(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, tuple]:
    """Training-only features and a Hann-windowed, detrended spectrum.

    The window and endpoint detrending reduce finite-window leakage; neither
    eliminates it. These are observed descriptors, not true analytic spectra.
    No family identity, validation target or test target is accepted here.
    """
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    if len(x) < 4 or x.shape != y.shape or not np.all(np.isfinite(y)):
        raise ValueError("at least four finite training observations are required")
    dx = np.diff(x)
    if not np.allclose(dx, dx[0]) or dx[0] <= 0:
        raise ValueError("spectral descriptors require an increasing uniform grid")
    centered = y - y.mean()
    centered = centered / max(float(centered.std()), 1e-12)
    trend = np.linspace(centered[0], centered[-1], len(y))
    spectrum_y = (centered - trend) * np.hanning(len(y))
    power = np.abs(np.fft.rfft(spectrum_y))[1:] ** 2
    angular = 2 * np.pi * np.fft.rfftfreq(len(y), d=float(dx[0]))[1:]
    if float(power.sum()) <= 1e-20:
        frequencies, probabilities = np.array([np.pi]), np.array([1.0])
    else:
        frequencies, probabilities = angular, power / power.sum()
    slope = np.diff(centered) / dx
    curvature = np.diff(slope) / float(dx[0])
    features = np.array([
        np.log1p(np.mean(slope ** 2)),
        np.log1p(np.mean(curvature ** 2)),
        np.log1p(np.sum(frequencies * probabilities) / np.pi),
        np.sum(probabilities[frequencies >= 4 * np.pi]),
        np.mean(centered ** 4),
        abs(centered[-1] - centered[0]),
    ], dtype=np.float64)
    return features, (frequencies, probabilities)


def fit_selector(features: np.ndarray, validation_errors: np.ndarray,
                 recipes: list[str], neighbors: int, floor: float) -> dict:
    """Fit a nearest-task selector using development validation errors only.

    validation_errors has shape (development_functions, recipes, seeds).
    Seeds are aggregated within each function before any arm is selected.
    """
    features = np.asarray(features, dtype=np.float64)
    errors = np.asarray(validation_errors, dtype=np.float64)
    if errors.ndim != 3 or errors.shape[:2] != (len(features), len(recipes)):
        raise ValueError("development error dimensions do not match features/recipes")
    if not np.all(np.isfinite(errors)) or np.any(errors < 0):
        raise ValueError("errors must be finite and nonnegative")
    per_task = np.log(np.median(errors, axis=2) + floor)
    mean, std = features.mean(axis=0), features.std(axis=0)
    std = np.maximum(std, 1e-12)
    global_scores = per_task.mean(axis=0)
    fixed = int(np.argmin(global_scores))
    unconditional = [i for i, name in enumerate(recipes) if not name.endswith("_spectral")]
    fixed_unconditional = min(unconditional, key=lambda i: global_scores[i])
    return {
        "method": "standardized_three_nearest_development_tasks",
        "neighbors": int(neighbors), "recipes": recipes,
        "feature_names": list(FEATURE_NAMES), "feature_mean": mean.tolist(),
        "feature_std": std.tolist(), "development_features": features.tolist(),
        "development_log_errors": per_task.tolist(),
        "global_recipe": recipes[fixed],
        "global_unconditional_recipe": recipes[fixed_unconditional],
        "global_development_scores": global_scores.tolist(),
    }


def choose_recipe(selector: dict, training_features: np.ndarray) -> str:
    """Select without any holdout error or task label."""
    mean, scale = np.asarray(selector["feature_mean"]), np.asarray(selector["feature_std"])
    database = (np.asarray(selector["development_features"]) - mean) / scale
    query = (np.asarray(training_features) - mean) / scale
    distances = np.sum((database - query) ** 2, axis=1)
    nearest = np.argsort(distances, kind="stable")[:selector["neighbors"]]
    score = np.asarray(selector["development_log_errors"])[nearest].mean(axis=0)
    return selector["recipes"][int(np.argmin(score))]
