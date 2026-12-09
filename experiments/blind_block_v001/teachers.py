"""Private, actually trained teachers for blind-block-v001.

The public fitting boundary is observations(): exactly eight keys, no generator,
family, teacher parameter, head, or evaluation data. This module never writes
files. Evaluation grids are generated only when evaluation_inputs() is called;
the caller must seal all candidate choices before calling it in a real run.

All generation choices below are frozen before production data are generated.
The scalar block is a prespecified, exclusively owned teacher component. Its
position is not discovered. The seven head scalars are fixed before training;
all fifty block scalars are optimized through the full nonlinear head.
"""
from __future__ import annotations

import copy
import hashlib
import json
import time

import numpy as np
from scipy.optimize import least_squares
from scipy.special import expit


ACTIVATIONS = ("relu", "sin", "tanh", "gaussian")
SPLIT_CODES = {"development": 0, "confirmation": 1, "out_of_family": 2}
FAMILIES = ("gated", "windowed", "phase", "softplus", "doublephase", "chirp")
GENERATOR_VERSION = "blind-block-v001-targets-1"
STREAM_LABELS = {
    "target": 101,
    "head": 201,
    "activations": 202,
    "initialization": 203,
    "validation": 401,
    "interior_test": 501,
    "exterior_test": 502,
}
# Uniform draws on these intervals; chirp has an independent equiprobable sign.
TARGET_RANGES = {
    "omega": (0.8, 3.2),
    "center": (-0.6, 0.6),
    "phase": (-np.pi, np.pi),
    "gate_slope": (1.0, 4.0),
    "width": (0.35, 0.9),
    "mod_freq": (0.8, 2.5),
    "mod_phase": (-np.pi, np.pi),
    "depth": (0.4, 1.5),
    "inner_freq": (0.8, 2.5),
    "inner_phase": (-np.pi, np.pi),
    "inner_depth": (0.3, 1.2),
    "chirp_magnitude": (0.35, 1.5),
}
HEAD_RANGES = {
    "beta": (0.7, 1.5),
    "gamma": (-0.5, 0.5),
    "b": (-0.5, 0.5),
    "alpha": (0.2, 0.6),
    "delta": (-0.25, 0.25),
    "e": (-0.25, 0.25),
}


def _rng(identity, name):
    return np.random.default_rng(
        np.random.SeedSequence([int(v) for v in identity] + [STREAM_LABELS[name]])
    )


def _canonical_sha(value):
    encoded = json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _midpoints(n, domain):
    n = int(n)
    domain = float(domain)
    if n <= 0 or not np.isfinite(domain) or domain <= 0:
        raise ValueError("positive sample count and domain required")
    return -domain + 2.0 * domain * (np.arange(n, dtype=np.float64) + 0.5) / n


def _as_x(x):
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 1 or not np.all(np.isfinite(x)):
        raise ValueError("x must be a finite one-dimensional array")
    return x


def _target_parameters(identity):
    rng = _rng(identity, "target")
    # A constant draw order is used for every family, including unused values.
    names = (
        "omega", "center", "phase", "gate_slope", "width", "mod_freq",
        "mod_phase", "depth", "inner_freq", "inner_phase", "inner_depth",
    )
    out = {name: float(rng.uniform(*TARGET_RANGES[name])) for name in names}
    magnitude = float(rng.uniform(*TARGET_RANGES["chirp_magnitude"]))
    out["chirp"] = magnitude * float(rng.choice([-1.0, 1.0]))
    return out


def _head_parameters(identity):
    rng = _rng(identity, "head")
    values = {name: float(rng.uniform(*bounds)) for name, bounds in HEAD_RANGES.items()}
    return [
        values["beta"], values["gamma"], values["b"], 1.0,
        values["alpha"], values["delta"], values["e"],
    ]


def specifications(q, split):
    """Return private specs in configured family/replicate order.

    Opaque IDs and fitting seeds use separate roots and never derive from the
    teacher/generator seed. They contain no family label. Ordering and all
    private generation fields are kept out of the fitter's observations.
    """
    if split not in SPLIT_CODES:
        raise ValueError("unknown split")
    if int(q["teacher"]["width"]) != 16:
        raise ValueError("this frozen teacher design requires width 16")
    settings = q[split]
    count = int(settings["per_family"])
    if count <= 0:
        raise ValueError("per_family must be positive")
    split_code = SPLIT_CODES[split]
    root = int(q["root_seeds"][split])
    out = []
    for family_index, family in enumerate(settings["families"]):
        if family not in FAMILIES:
            raise ValueError("unknown latent target family")
        for within_index in range(count):
            position = len(out)
            identity = [root, int(family_index), int(within_index)]
            id_rng = np.random.default_rng(np.random.SeedSequence([
                int(q["root_seeds"]["opaque_ids"]), split_code, position,
            ]))
            fit_rng = np.random.default_rng(np.random.SeedSequence([
                int(q["root_seeds"]["fit_ids"]), split_code, position,
            ]))
            opaque_id = "bb-" + id_rng.bytes(16).hex()
            fit_seed = int(fit_rng.integers(0, 2**63 - 1, dtype=np.int64))
            acts = list(ACTIVATIONS) * 4
            _rng(identity, "activations").shuffle(acts)
            out.append({
                "id": opaque_id,
                "split": split,
                "family": family,
                "identity": identity,
                "fit_seed": fit_seed,
                "generator_version": GENERATOR_VERSION,
                "target": _target_parameters(identity),
                "acts": acts,
                "head": _head_parameters(identity),
            })
    if len({s["id"] for s in out}) != len(out):
        raise RuntimeError("opaque-ID collision")
    if len({s["fit_seed"] for s in out}) != len(out):
        raise RuntimeError("fitting-seed collision")
    return out


def _raw_target(family, p, x):
    x = _as_x(x)
    angle = p["omega"] * x + p["phase"]
    if family == "gated":
        return expit(p["gate_slope"] * (x - p["center"])) * np.sin(angle)
    if family == "windowed":
        return np.exp(-0.5 * ((x - p["center"]) / p["width"]) ** 2) * np.sin(angle)
    if family == "phase":
        return np.sin(angle + p["depth"] * np.sin(p["mod_freq"] * x + p["mod_phase"]))
    if family == "softplus":
        return np.logaddexp(0.0, p["omega"] * (x - p["center"]))
    if family == "doublephase":
        inner = p["mod_freq"] * x + p["mod_phase"]
        inner = inner + p["inner_depth"] * np.sin(p["inner_freq"] * x + p["inner_phase"])
        return np.sin(angle + p["depth"] * np.sin(inner))
    if family == "chirp":
        return np.sin(angle + p["chirp"] * x * x)
    raise ValueError("unknown latent target family")


def _activation(name, z):
    if name == "relu":
        return np.maximum(z, 0.0), (z > 0.0).astype(np.float64)
    if name == "sin":
        return np.sin(z), np.cos(z)
    if name == "tanh":
        h = np.tanh(z)
        return h, 1.0 - h * h
    if name == "gaussian":
        h = np.exp(-0.5 * z * z)
        return h, -z * h
    raise ValueError("unknown activation")


def _block_forward(p, acts, x, jac=False):
    x = _as_x(x)
    p = np.asarray(p, dtype=np.float64)
    if p.ndim != 1 or len(p) != 3 * len(acts) + 2 or not np.all(np.isfinite(p)):
        raise ValueError("invalid parallel-block parameter vector")
    y = p[-2] * x + p[-1]
    j = np.zeros((len(x), len(p)), dtype=np.float64) if jac else None
    for i, name in enumerate(acts):
        w, b, a = p[3 * i:3 * i + 3]
        h, dh = _activation(name, w * x + b)
        y = y + a * h
        if jac:
            j[:, 3 * i] = a * dh * x
            j[:, 3 * i + 1] = a * dh
            j[:, 3 * i + 2] = h
    if jac:
        j[:, -2] = x
        j[:, -1] = 1.0
        return y, j
    return y


def head_predict(head, x, z):
    """D(x,z); x/z broadcasting also permits constant-mean ablation."""
    h = np.asarray(head, dtype=np.float64)
    if h.shape != (7,) or not np.all(np.isfinite(h)):
        raise ValueError("head must have seven finite scalars")
    beta, gamma, b, one, alpha, delta, e = h
    x = np.asarray(x, dtype=np.float64)
    z = np.asarray(z, dtype=np.float64)
    return one * z + alpha * np.tanh(beta * z + gamma * x + b) + delta * x + e


def _full_forward(p, acts, head, x, jac=False):
    if not jac:
        return head_predict(head, x, _block_forward(p, acts, x))
    z, j = _block_forward(p, acts, x, jac=True)
    beta, gamma, b, one, alpha, _, _ = head
    t = np.tanh(beta * z + gamma * x + b)
    multiplier = one + alpha * beta * (1.0 - t * t)
    return head_predict(head, x, z), multiplier[:, None] * j


def _error(y, target):
    difference = np.asarray(y) - np.asarray(target)
    return float(np.sqrt(np.mean(difference * difference))), float(np.max(np.abs(difference)))


def train_teacher(spec, q):
    """One full-network TRF fit. No retries, quality filtering, or result I/O."""
    cpu_start, wall_start = time.process_time(), time.perf_counter()
    if int(q["teacher"]["width"]) != 16 or len(spec["acts"]) != 16:
        raise ValueError("the teacher requires sixteen units")
    if any(spec["acts"].count(name) != 4 for name in ACTIVATIONS):
        raise ValueError("the teacher must have four units of every activation")
    tq, oq = q["teacher"], q["observations"]
    x = _midpoints(tq["n_train"], oq["domain"])
    raw = _raw_target(spec["family"], spec["target"], x)
    target_mean = float(raw.mean())
    target_std_actual = float(raw.std(ddof=0))
    target_sd = max(target_std_actual, float(oq["scale_floor"]))
    if not np.isfinite(target_sd) or target_sd <= 0:
        raise ValueError("invalid target normalization")
    target = (raw - target_mean) / target_sd
    acts = list(spec["acts"])
    head = [float(v) for v in spec["head"]]
    if head[3] != 1.0:
        raise ValueError("the fixed identity path must have coefficient one")
    for name, value in zip(("beta", "gamma", "b", "alpha", "delta", "e"), head[:3] + head[4:]):
        lo, hi = HEAD_RANGES[name]
        if not lo <= value <= hi:
            raise ValueError("head outside frozen range")
    head_hash = _canonical_sha(head)
    bound = float(tq["bound"])
    if bound <= 0.001:
        raise ValueError("coefficient bound must exceed initialization margin")
    rng = _rng(spec["identity"], "initialization")
    p0 = np.zeros(50, dtype=np.float64)
    columns = []
    output_indices = []
    for i, name in enumerate(acts):
        p0[3 * i] = float(rng.uniform(0.3, 4.0)) * float(rng.choice([-1.0, 1.0]))
        p0[3 * i + 1] = float(rng.uniform(-2.0, 2.0))
        columns.append(_activation(name, p0[3 * i] * x + p0[3 * i + 1])[0])
        output_indices.append(3 * i + 2)
    design = np.column_stack(columns + [x, np.ones_like(x)])
    output_indices.extend([48, 49])
    # This LS initializes the block against the latent target; it does not
    # claim to solve the nonlinear full-head problem or bounded LS exactly.
    p0[output_indices] = np.linalg.lstsq(design, target, rcond=1e-10)[0]
    p0 = np.clip(p0, -bound + 0.001, bound - 0.001)
    initial_rmse, initial_max = _error(_full_forward(p0, acts, head, x), target)
    calls = {"residual": 0, "jacobian": 0}

    def residual(p):
        calls["residual"] += 1
        return _full_forward(p, acts, head, x) - target

    def jacobian(p):
        calls["jacobian"] += 1
        return _full_forward(p, acts, head, x, jac=True)[1]

    opt_cpu, opt_wall = time.process_time(), time.perf_counter()
    result = least_squares(
        residual, p0, jac=jacobian, method="trf", bounds=(-bound, bound),
        max_nfev=int(tq["max_nfev"]), ftol=float(tq["ftol"]),
        xtol=float(tq["xtol"]), gtol=float(tq["gtol"]),
    )
    optimizer_cpu = time.process_time() - opt_cpu
    optimizer_wall = time.perf_counter() - opt_wall
    if not np.all(np.isfinite(result.x)) or not np.all(np.isfinite(result.fun)):
        raise FloatingPointError("nonfinite teacher fit")
    if _canonical_sha(head) != head_hash:
        raise RuntimeError("fixed head changed during teacher training")
    fitted = _full_forward(result.x, acts, head, x)
    train_rmse, train_max = _error(fitted, target)
    training = {
        "nfev": int(result.nfev),
        "njev": int(result.njev or 0),
        "status": int(result.status),
        "success": bool(result.success),
        "message": str(result.message),
        "cpu_seconds": float(time.process_time() - cpu_start),
        "wall_seconds": float(time.perf_counter() - wall_start),
        "optimizer_cpu_seconds": float(optimizer_cpu),
        "optimizer_wall_seconds": float(optimizer_wall),
        "target_mean": target_mean,
        "target_sd": target_sd,
        "target_std_actual": target_std_actual,
        "target_scale_floor_used": bool(target_std_actual < float(oq["scale_floor"])),
        "train_rmse": train_rmse,
        "train_max": train_max,
        "initial_rmse": initial_rmse,
        "initial_max": initial_max,
        "residual_calls": int(calls["residual"]),
        "jacobian_calls": int(calls["jacobian"]),
        "output_ls_calls": 1,
        "active_mask": [int(v) for v in result.active_mask],
        "boundary_count": int(np.count_nonzero(np.abs(result.x) >= bound - 1e-7 * bound)),
        "optimality": float(result.optimality),
        "n_train": int(tq["n_train"]),
        "domain": float(oq["domain"]),
        "ls_rcond": 1e-10,
        "optimized_block_scalars": 50,
        "fixed_head_scalars": 7,
    }
    record = {
        "id": str(spec["id"]), "split": str(spec["split"]),
        "family": str(spec["family"]), "identity": list(spec["identity"]),
        "fit_seed": int(spec["fit_seed"]), "spec": copy.deepcopy(spec),
        "bundle": {"schema": 1, "kind": "teacher", "acts": acts,
                   "p": result.x.tolist(), "head": head},
        "p0": p0.tolist(), "training": training, "head_sha256": head_hash,
        "provenance": {"generator_version": GENERATOR_VERSION,
                       "stream_labels": dict(STREAM_LABELS),
                       "dtype": "float64", "normalization_ddof": 0,
                       "relu_derivative_at_zero": 0.0},
    }
    # Validate serialization here without any file-system side effects.
    json.dumps(record, allow_nan=False)
    return record


def block_predict(record, x):
    bundle = record["bundle"]
    return _block_forward(bundle["p"], bundle["acts"], x)


def full_predict(record, x):
    return head_predict(record["bundle"]["head"], x, block_predict(record, x))


def _unique_uniform(rng, low, high, n, forbidden):
    used = set(float(v) for v in forbidden)
    values = []
    for _ in range(int(n)):
        while True:
            v = float(rng.uniform(low, high))
            if low < v < high and v not in used:
                used.add(v)
                values.append(v)
                break
    return np.sort(np.asarray(values, dtype=np.float64))


def _validation_inputs(record, q):
    oq = q["observations"]
    domain = float(oq["domain"])
    train = _midpoints(oq["n_train"], domain)
    construction = _midpoints(q["teacher"]["n_train"], domain)
    return _unique_uniform(
        _rng(record["spec"]["identity"], "validation"), -domain, domain,
        oq["n_val"], np.concatenate([train, construction]),
    )


def observations(record, q):
    """The sole eight-key, local-I/O-only interface available to the fitter."""
    oq = q["observations"]
    x = _midpoints(oq["n_train"], oq["domain"])
    xv = _validation_inputs(record, q)
    raw = block_predict(record, x)
    mu = float(raw.mean())
    sd = max(float(raw.std(ddof=0)), float(oq["scale_floor"]))
    if not np.isfinite(sd) or sd <= 0:
        raise ValueError("invalid observed block normalization")
    return {
        "id": record["id"], "fit_seed": int(record["fit_seed"]),
        "x": x, "y": (raw - mu) / sd,
        "xv": xv, "yv": (block_predict(record, xv) - mu) / sd,
        "mu": mu, "sd": sd,
    }


def _stratified_jitter(rng, low, high, n, forbidden):
    n = int(n)
    if n <= 0 or not low < high:
        raise ValueError("invalid stratified grid")
    edges = np.linspace(float(low), float(high), n + 1, dtype=np.float64)
    used = set(float(v) for v in forbidden)
    result = []
    for left, right in zip(edges[:-1], edges[1:]):
        while True:
            v = float(left + (right - left) * rng.random())
            if left < v < right and v not in used:
                used.add(v)
                result.append(v)
                break
    return np.asarray(result, dtype=np.float64)


def evaluation_inputs(record, q):
    """Generate held-out grids only after the caller's candidate seal.

    Returns {'xt': interior, 'xo': exterior}. Unit tests use unrelated fixture
    seeds; production callers must not invoke this while selecting candidates.
    All points are disjoint from local train/validation and construction grids.
    """
    oq = q["observations"]
    domain, outer = float(oq["domain"]), float(oq["outer"])
    n_outer = int(oq["n_outer"])
    if not 0 < domain < outer or n_outer <= 0 or n_outer % 2:
        raise ValueError("positive even exterior count and outer > domain required")
    forbidden = np.concatenate([
        _midpoints(oq["n_train"], domain),
        _midpoints(q["teacher"]["n_train"], domain),
        _validation_inputs(record, q),
    ])
    identity = record["spec"]["identity"]
    xt = _stratified_jitter(
        _rng(identity, "interior_test"), -domain, domain, oq["n_test"], forbidden,
    )
    exterior_rng = _rng(identity, "exterior_test")
    left = _stratified_jitter(exterior_rng, -outer, -domain, n_outer // 2, forbidden)
    right = _stratified_jitter(exterior_rng, domain, outer, n_outer // 2, forbidden)
    xo = np.concatenate([left, right])
    return {"xt": xt, "xo": xo}


def reference_target(record, x):
    """Construction target for evaluation of teacher quality, never fitting."""
    spec, training = record["spec"], record["training"]
    raw = _raw_target(spec["family"], spec["target"], x)
    return (raw - training["target_mean"]) / training["target_sd"]
