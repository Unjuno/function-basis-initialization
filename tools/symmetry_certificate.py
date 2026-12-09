#!/usr/bin/env python3
"""Executable certificate for the explicit sign/phase orbit of a 3-sine model.

This certifies an algebraic reparameterization; it does not reduce parameter
count, identify all functionally equivalent networks, or establish new elements.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path
import platform
import sys

import numpy as np

SEED = 202612090901
N_BASES = 64
GRID_POINTS = 2049
PREDICTION_ATOL = 1e-11
CANONICAL_ATOL = 1e-12
WI = (0, 2, 5)
BI = (1, 3, 6)
OUTGOING = (4, 7, 8)


def checked_parameters(p):
    result = np.asarray(p, dtype=np.float64)
    if result.shape != (11,) or not np.isfinite(result).all():
        raise ValueError("parameters must contain exactly 11 finite real values")
    return result


def predict(p, x):
    """Independent direct expression, in the archived implementation's order."""
    p = checked_parameters(p)
    x = np.asarray(x, dtype=np.float64)
    return (p[8] * np.sin(p[5] * x + p[6] + p[7] *
            np.sin(p[2] * x + p[3] + p[4] *
            np.sin(p[0] * x + p[1]))) + p[9] * x + p[10])


def transform(p, epsilon, parity):
    """Enumerated sign and pi-phase transform, with phases in [-pi, pi).

    epsilon has entries -1 or +1. parity has entries 0 or 1.
    This is 64 representatives modulo independent 2*pi phase shifts.
    """
    p = checked_parameters(p)
    if tuple(epsilon) not in tuple(itertools.product((-1, 1), repeat=3)):
        raise ValueError("epsilon must contain three signs")
    if tuple(parity) not in tuple(itertools.product((0, 1), repeat=3)):
        raise ValueError("parity must contain three binary integers")
    q = p.copy()
    sigma = [e * (-1) ** k for e, k in zip(epsilon, parity)]
    for i, (wi, bi) in enumerate(zip(WI, BI)):
        q[wi] = epsilon[i] * p[wi]
        q[bi] = (epsilon[i] * p[bi] + parity[i] * np.pi + np.pi) % (
            2 * np.pi) - np.pi
    q[4] = epsilon[1] * sigma[0] * p[4]
    q[7] = epsilon[2] * sigma[1] * p[7]
    q[8] = sigma[2] * p[8]
    return q


def canonicalize(p):
    """Canonical representative of this orbit: w_i>0 and 0<=b_i<pi.

    Zero frequencies are deliberately rejected. Degenerate couplings and
    other equivalent architectures are outside the completeness claim.
    Input coefficients are unrestricted finite reals; this function does
    not assert membership in any particular fitted parameter bounds.
    """
    q = checked_parameters(p).copy()
    if np.any(q[list(WI)] == 0):
        raise ValueError("zero frequency is outside the canonicalization domain")
    for i, (wi, bi, outgoing) in enumerate(zip(WI, BI, OUTGOING)):
        if q[wi] < 0:
            q[wi] = -q[wi]
            q[bi] = -q[bi]
            if i > 0:
                q[wi + 2] *= -1  # Incoming coupling of this node.
            q[outgoing] *= -1
        shift = math.floor(float(q[bi] / np.pi))
        q[bi] -= shift * np.pi
        if shift % 2:
            q[outgoing] *= -1
        # For the bounded input range verified below, no endpoint repair is
        # needed. A floating-point endpoint ambiguity must fail visibly.
        if not (q[wi] > 0 and 0 <= q[bi] < np.pi):
            raise ArithmeticError("phase reduction hit a floating-point boundary")
    return q


def cpu_model():
    path = Path("/proc/cpuinfo")
    if path.exists():
        for line in path.read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    return platform.processor() or "not reported"


def certificate():
    rng = np.random.default_rng(SEED)
    x = np.linspace(-4.0, 4.0, GRID_POINTS)
    records = []
    maxima = {"symmetry_prediction_difference": 0.0,
              "canonical_prediction_difference": 0.0,
              "canonical_coefficient_difference": 0.0}
    for index in range(N_BASES):
        p = rng.uniform(-1.7, 1.7, 11)
        p[list(WI)] = rng.uniform(0.4, 5.0, 3) * rng.choice((-1., 1.), 3)
        p[list(BI)] = rng.uniform(-3.0, 3.0, 3)
        baseline = predict(p, x)
        canonical = canonicalize(p)
        max_predict = 0.0
        max_canonical_predict = float(np.max(np.abs(
            predict(canonical, x) - baseline)))
        max_canonical_coeff = 0.0
        vectors = []
        for epsilon in itertools.product((-1, 1), repeat=3):
            for parity in itertools.product((0, 1), repeat=3):
                transformed = transform(p, epsilon, parity)
                vectors.append(tuple(transformed))
                assert np.max(np.abs(transformed)) <= 20
                max_predict = max(max_predict, float(np.max(np.abs(
                    predict(transformed, x) - baseline))))
                normalized = canonicalize(transformed)
                max_canonical_coeff = max(max_canonical_coeff, float(
                    np.max(np.abs(normalized - canonical))))
                max_canonical_predict = max(max_canonical_predict, float(
                    np.max(np.abs(predict(normalized, x) - baseline))))
        assert len(set(vectors)) == 64
        assert max_predict < PREDICTION_ATOL
        assert max_canonical_predict < PREDICTION_ATOL
        assert max_canonical_coeff < CANONICAL_ATOL
        records.append({
            "index": index, "base": p.tolist(),
            "canonical": canonical.tolist(), "distinct_orbit_representatives": 64,
            "symmetry_prediction_difference": max_predict,
            "canonical_prediction_difference": max_canonical_predict,
            "canonical_coefficient_difference": max_canonical_coeff,
        })
        for name in maxima:
            maxima[name] = max(maxima[name], records[-1][name])
    zero_frequency = np.ones(11)
    zero_frequency[0] = 0
    try:
        canonicalize(zero_frequency)
    except ValueError:
        zero_rejected = True
    else:
        raise AssertionError("zero frequency must be rejected")
    invalid_checks = 0
    for invalid in (np.zeros(10), np.r_[np.ones(10), np.nan]):
        try:
            canonicalize(invalid)
        except ValueError:
            invalid_checks += 1
        else:
            raise AssertionError("invalid parameters must be rejected")
    boundary_checks = 0
    for phase in (-20., -2 * np.pi, -np.pi, 0., np.pi, 2 * np.pi, 20.):
        for sign in (-1., 1.):
            p = np.array([sign, phase, sign * 2, phase, .5,
                          sign * 3, phase, -.7, .8, .2, -.1])
            q = canonicalize(p)
            assert np.all(q[list(WI)] > 0)
            assert np.all(q[list(BI)] >= 0)
            assert np.all(q[list(BI)] < np.pi)
            assert np.max(np.abs(predict(q, x) - predict(p, x))) < PREDICTION_ATOL
            boundary_checks += 1
    return {
        "schema": "three_sine_symmetry_certificate_v1",
        "decision": "PASS", "seed": SEED, "base_vectors": N_BASES,
        "orbit_representatives_per_base": 64, "grid_points": GRID_POINTS,
        "grid_interval": [-4, 4], "dtype": "float64",
        "prediction_atol": PREDICTION_ATOL, "canonical_atol": CANONICAL_ATOL,
        "maxima": maxima,
        "self_checks": {"zero_frequency_rejected": zero_rejected,
                        "invalid_inputs_rejected": invalid_checks,
                        "phase_endpoint_cases": boundary_checks},
        "limitations": [
            "Algebraic invariance follows from the accompanying proof; this grid is a numerical check.",
            "Canonicalization identifies only the specified sign/phase orbit with nonzero frequencies.",
            "Equal functions outside this orbit can have different canonical vectors.",
            "A fixed 11-parameter architecture remains fixed; no compression or element recognition is claimed.",
            "Finite checks do not certify floating-point behavior for every finite input parameter.",
        ],
        "environment": {"python": platform.python_version(),
                        "numpy": np.__version__, "platform": platform.platform(),
                        "cpu_model": cpu_model(), "clock": "not measured",
                        "hardware": "CPU", "quantization": None,
                        "batch": GRID_POINTS},
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "records": records,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path,
                        help="New JSON file; existing files are never replaced.")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output already exists")
    result = certificate()
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, allow_nan=False)
        handle.write("\n")
    print(json.dumps({key: result[key] for key in (
        "decision", "base_vectors", "maxima", "self_checks", "source_sha256")}))


if __name__ == "__main__":
    main()

