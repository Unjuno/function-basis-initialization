"""Small scalar models and minimal, self-contained deployment serialization.

No teacher generator, labels, or source-family information is imported here.
"""
from __future__ import annotations

import itertools
import json

import numpy as np


ACTIVATIONS = ("relu", "sin", "tanh", "gaussian")


def candidate_bank():
    """Return the frozen 39-candidate order specified in CONTRACT.md."""
    models = [dict(id=0, name="affine", top="affine", acts=[], slots=2)]

    def add(top, acts):
        acts = list(acts)
        models.append(dict(id=len(models), name=top + ":" + "-".join(acts),
                           top=top, acts=acts, slots=3 * len(acts) + 2))

    for activation in ACTIVATIONS:
        add("parallel", (activation,))
    for pair in itertools.combinations_with_replacement(ACTIVATIONS, 2):
        add("parallel", pair)
    for pair in itertools.product(ACTIVATIONS, repeat=2):
        add("chain", pair)
    for width in (3, 4):
        for activation in ACTIVATIONS:
            add("parallel", (activation,) * width)
    assert len(models) == 39
    return models


def _shape(arm):
    top = arm["top"]
    acts = arm["acts"]
    if any(k not in ACTIVATIONS for k in acts):
        raise ValueError("Unknown activation")
    if top == "affine":
        if acts:
            raise ValueError("Affine models have no activations")
        size = 2
    elif top == "parallel":
        if not acts:
            raise ValueError("Parallel models require at least one activation")
        size = 3 * len(acts) + 2
    elif top == "chain":
        if len(acts) != 2:
            raise ValueError("This frozen candidate bank uses two-node chains")
        size = 8
    else:
        raise ValueError("Unknown topology")
    if "slots" in arm and arm["slots"] != size:
        raise ValueError("Stored slot count disagrees with the model")
    return size


def _arrays(p, arm, x):
    p = np.asarray(p, dtype=np.float64)
    x = np.asarray(x, dtype=np.float64)
    if p.ndim != 1 or len(p) != _shape(arm):
        raise ValueError("Incorrect parameter-vector shape")
    if x.ndim != 1:
        raise ValueError("Inputs must be a one-dimensional sample vector")
    return p, x


def _activation(name, z):
    if name == "relu":
        return np.maximum(0., z), (z > 0.).astype(np.float64)
    if name == "sin":
        return np.sin(z), np.cos(z)
    if name == "tanh":
        value = np.tanh(z)
        return value, 1. - value * value
    if name == "gaussian":
        with np.errstate(over="ignore", under="ignore"):
            value = np.exp(-.5 * z * z)
        return value, -z * value
    raise ValueError("Unknown activation")


def output_indices(arm):
    size = _shape(arm)
    if arm["top"] == "affine":
        return [0, 1]
    if arm["top"] == "parallel":
        return [3 * j + 2 for j in range(len(arm["acts"]))] + [size - 2, size - 1]
    return [5, 6, 7]


def basis(p, arm, x):
    """Linear-output design matrix, ordered exactly as output_indices(arm)."""
    p, x = _arrays(p, arm, x)
    if arm["top"] == "affine":
        return np.column_stack((x, np.ones(len(x))))
    if arm["top"] == "parallel":
        features = [_activation(kind, p[3 * j] * x + p[3 * j + 1])[0]
                    for j, kind in enumerate(arm["acts"])]
    else:
        first = _activation(arm["acts"][0], p[0] * x + p[1])[0]
        second = _activation(arm["acts"][1], p[2] * x + p[3] * first + p[4])[0]
        features = [second]
    return np.column_stack([*features, x, np.ones(len(x))])


def predict(p, arm, x, jac=False):
    p, x = _arrays(p, arm, x)
    size = len(p)
    y = p[-2] * x + p[-1]
    J = np.zeros((len(x), size), dtype=np.float64) if jac else None
    if arm["top"] == "parallel":
        for j, kind in enumerate(arm["acts"]):
            start = 3 * j
            w, bias, amplitude = p[start:start + 3]
            value, derivative = _activation(kind, w * x + bias)
            y = y + amplitude * value
            if jac:
                J[:, start] = amplitude * derivative * x
                J[:, start + 1] = amplitude * derivative
                J[:, start + 2] = value
    elif arm["top"] == "chain":
        first, dfirst = _activation(arm["acts"][0], p[0] * x + p[1])
        second, dsecond = _activation(arm["acts"][1], p[2] * x + p[3] * first + p[4])
        y = y + p[5] * second
        if jac:
            factor = p[5] * dsecond
            J[:, 0] = factor * p[3] * dfirst * x
            J[:, 1] = factor * p[3] * dfirst
            J[:, 2] = factor * x
            J[:, 3] = factor * first
            J[:, 4] = factor
            J[:, 5] = second
    if jac:
        J[:, -2] = x
        J[:, -1] = 1.
        return y, J
    return y


def random_parameters(arm, rng, bound):
    """Draw internal coefficients; leave every linear-output coefficient zero."""
    size = _shape(arm)
    if not np.isfinite(bound) or bound <= .001:
        raise ValueError("Coefficient bound must exceed the interior clipping margin")
    p = np.zeros(size, dtype=np.float64)
    if arm["top"] == "parallel":
        for j in range(len(arm["acts"])):
            p[3 * j] = rng.uniform(.3, 4.) * rng.choice([-1, 1])
            p[3 * j + 1] = rng.uniform(-2., 2.)
    elif arm["top"] == "chain":
        p[0] = rng.uniform(.3, 4.) * rng.choice([-1, 1])
        p[1] = rng.uniform(-2., 2.)
        p[2] = rng.uniform(.3, 4.) * rng.choice([-1, 1])
        p[3] = rng.uniform(-2., 2.)
        p[4] = rng.uniform(-2., 2.)
    return np.clip(p, -bound + .001, bound - .001)


def calibrate(p, arm, x, y, q):
    """One unconstrained output LS, followed by clipping; not bounded-LS optimality.

    The returned parameter array is new and the supplied p is never modified.
    """
    settings = q["fitting"]
    p, x = _arrays(p, arm, x)
    y = np.asarray(y, dtype=np.float64)
    if y.shape != x.shape or not len(x):
        raise ValueError("Observation shapes disagree")
    bound = float(settings["bound"])
    if bound <= .001 or not np.isfinite(bound):
        raise ValueError("Invalid coefficient bound")
    result = p.copy()
    coefficients = np.linalg.lstsq(basis(result, arm, x), y, rcond=settings["rcond"])[0]
    result[output_indices(arm)] = coefficients
    result = np.clip(result, -bound + .001, bound - .001)
    if not np.isfinite(result).all():
        raise FloatingPointError("Nonfinite output calibration")
    return result


def denormalize(p, arm, mu, sd):
    """Fold training output normalization into existing linear-output slots."""
    p = np.asarray(p, dtype=np.float64)
    if p.ndim != 1 or len(p) != _shape(arm):
        raise ValueError("Incorrect parameter-vector shape")
    if not np.isfinite(mu) or not np.isfinite(sd) or sd <= 0:
        raise ValueError("Invalid output normalization")
    out = p.copy()
    out[output_indices(arm)] *= float(sd)
    out[-1] += float(mu)
    if not np.isfinite(out).all():
        raise FloatingPointError("Nonfinite deployed coefficients")
    return out


def select(records, q, stage="fit"):
    if not records:
        raise ValueError("Cannot select from empty records")
    if stage not in ("fit", "fixed"):
        raise ValueError("Selection stage must be fit or fixed")
    field = "val" if stage == "fit" else "initial_val"
    threshold = np.array([q["thresholds"]["rmse"], q["thresholds"]["max_abs"]], dtype=np.float64)
    if np.any(threshold <= 0) or not np.isfinite(threshold).all():
        raise ValueError("Error thresholds must be positive and finite")
    risks = []
    feasible = []
    for index, record in enumerate(records):
        errors = np.asarray(record[field], dtype=np.float64)
        if errors.shape != (2,) or np.any(errors < 0) or not np.isfinite(errors).all():
            raise ValueError("Stored validation errors must be nonnegative and finite")
        risks.append(float(np.max(errors / threshold)))
        if np.all(errors <= threshold):
            feasible.append(index)
    if feasible:
        return min(feasible, key=lambda index: (records[index]["slots"], risks[index], index))
    return min(range(len(records)), key=lambda index: (risks[index], records[index]["slots"], index))


def student_bundle(arm, p_raw, head):
    p = np.asarray(p_raw, dtype=np.float64)
    head = np.asarray(head, dtype=np.float64)
    if p.shape != (_shape(arm),) or head.shape != (7,):
        raise ValueError("Incorrect deployment shape")
    if not np.isfinite(p).all() or not np.isfinite(head).all():
        raise ValueError("Nonfinite deployment coefficient")
    return dict(schema=1, kind="student", graph=dict(top=arm["top"], acts=list(arm["acts"])),
                p=p.tolist(), head=head.tolist())


def deploy_predict(bundle, x):
    """Evaluate the minimal teacher or student bundle with the frozen head."""
    if bundle["schema"] != 1:
        raise ValueError("Unsupported deployment schema")
    if bundle["kind"] == "student":
        model = bundle["graph"]
    elif bundle["kind"] == "teacher":
        model = dict(top="parallel", acts=bundle["acts"])
    else:
        raise ValueError("Unsupported deployment kind")
    x = np.asarray(x, dtype=np.float64)
    z = predict(bundle["p"], model, x)
    head = np.asarray(bundle["head"], dtype=np.float64)
    if head.shape != (7,):
        raise ValueError("The frozen head must have seven coefficients")
    beta, gamma, bias, one, alpha, delta, intercept = head
    return one * z + alpha * np.tanh(beta * z + gamma * x + bias) + delta * x + intercept


def deployment_sizes(bundle):
    """Count stored coefficients and canonical deployable JSON, not fitted degrees."""
    serialized = json.dumps(bundle, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    count = len(bundle["p"]) + len(bundle["head"])
    return dict(scalar_count=count, coefficient_bytes=8 * count, json_bytes=len(serialized))
