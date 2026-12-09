"""Read-only verification from sealed coefficients, without importing the fitter.

This verifies predictions and bookkeeping, not the optimizer's original path or
every initializer candidate. No result file is created or overwritten.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.optimize import brentq
from scipy.stats import binom
from threadpoolctl import threadpool_limits


ROOT = Path(__file__).resolve().parent
TOL = 1e-9


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def rng(identity, part):
    data = json.dumps([identity, part], separators=(",", ":")).encode()
    seed = int.from_bytes(hashlib.sha256(data).digest()[:8], "little")
    return np.random.default_rng(seed)


def prediction(coefficients, x):
    p = np.asarray(coefficients, dtype=float)
    value = np.sin(p[0] * x + p[1])
    for index in range(2, len(p) - 3, 3):
        value = np.sin(p[index] * x + p[index + 1] + p[index + 2] * value)
    return p[-3] * value + p[-2] * x + p[-1]


def true_values(t, x, cfg):
    a = np.sin(t["m2"] * x + t["q2"])
    a = np.sin(t["m"] * x + t["q"] + t["d2"] * a)
    a = np.sin(t["w"] * x + t["p"] + t["d"] * a) + t["l"] * x
    if t["condition"] == "perturbed":
        a += cfg["perturbation_amplitude"] * np.sin(cfg["perturbation_frequency"] * x + t["extra_phase"])
    return a


def check_task_manifest(t, cfg):
    condition, index = t["condition"], t["index"]
    assert t["identity"] == [cfg["root_seeds"][condition], 2, index]
    assert 0 <= index < cfg["counts"][condition]
    r = np.random.default_rng(np.random.SeedSequence(t["identity"]))
    fields = [("w", 1.6, 6.4), ("p", -1, 1), ("m", .8, 2.5), ("q", -1, 1),
              ("d", .4, 1.5), ("m2", .8, 2.8), ("q2", -1, 1), ("d2", .35, 1.3),
              ("g", 2, 6), ("c", -.6, .6), ("g2", 1.1, 2.8), ("c2", -.6, .6), ("b", .5, 1.5)]
    for name, low, high in fields:
        assert t[name] == r.uniform(low, high), name
    expected_l = r.choice([-1, 1]) * r.uniform(.15, .45) if index % 2 else 0.
    assert t["l"] == expected_l
    assert t["jump"] == r.uniform(-.4, .4)
    assert t["height"] == r.choice([-1, 1]) * r.uniform(.8, 1.4)
    if condition == "perturbed":
        assert t["extra_phase"] == rng(t["identity"], "extra").uniform(-np.pi, np.pi)


def all_data(t, cfg):
    x = -2 + (np.arange(96) + .5) / 24
    old = np.sort(np.random.default_rng(np.random.SeedSequence(t["identity"] + [991])).uniform(-2, 2, 96))
    rr = rng(t["identity"], "mixed_validation_positions")
    center = rr.uniform(-2, 2, 80)
    lower = -4 + (np.arange(8) + rr.uniform(0, 1, 8)) / 4
    upper = 2 + (np.arange(8) + rr.uniform(0, 1, 8)) / 4
    mixed = np.sort(np.concatenate((lower, center, upper)))
    xt = -2 + (np.arange(512) + .5) / 128
    xo = np.concatenate((np.linspace(-4, -2, 257)[:-1], np.linspace(2, 4, 257)[1:]))
    assert len(np.unique(np.concatenate((x, old, mixed)))) == 288
    assert all(len(np.intersect1d(observed, held)) == 0 for observed in (x, old, mixed) for held in (xt, xo))
    y = true_values(t, x, cfg)
    mu, sd = y.mean(), y.std()
    datasets = {name: (points, (true_values(t, points, cfg) - mu) / sd)
                for name, points in (("train", x), ("interior", old), ("mixed", mixed), ("inner", xt), ("outer", xo))}
    if t["condition"] == "noise":
        datasets["train"][1][:] += rng(t["identity"], "noise_train").normal(0, cfg["noise_sd"], 96)
        for layout in ("interior", "mixed"):
            datasets[layout][1][:] += rng(t["identity"], "noise_val_" + layout).normal(0, cfg["noise_sd"], 96)
    return datasets, float(mu), float(sd)


def error(p, data):
    delta = prediction(p, data[0]) - data[1]
    return np.array([np.linalg.norm(delta) / np.sqrt(len(delta)), np.max(np.abs(delta))])


def risk(pair, cfg):
    return max(float(pair[0]) / cfg["rmse_threshold"], float(pair[1]) / cfg["max_error_threshold"])


def cp(k, n):
    lo = 0. if k == 0 else brentq(lambda p: binom.sf(k - 1, n, p) - .025, 0, 1, xtol=1e-14)
    hi = 1. if k == n else brentq(lambda p: binom.cdf(k, n, p) - .025, 0, 1, xtol=1e-14)
    return lo, hi


def resample_ratio(rows, baseline, field, cfg):
    generator = np.random.default_rng(cfg["bootstrap_seed"])
    accumulator = np.zeros((cfg["bootstrap_draws"], 2))
    for parity in (0, 1):
        pairs = np.array([(rows[i][field], baseline[i][field]) for i in range(parity, len(rows), 2)], dtype=float)
        draw = generator.integers(len(pairs), size=(cfg["bootstrap_draws"], len(pairs)))
        accumulator += pairs[draw].sum(axis=1) / (2 * len(pairs))
    ratios = accumulator[:, 0] / accumulator[:, 1]
    return dict(ratio=sum(r[field] for r in rows) / sum(r[field] for r in baseline),
                p05=float(np.quantile(ratios, .05)), p95=float(np.quantile(ratios, .95)))


def verify(directory):
    q = Path(directory).resolve()
    pre = json.loads((q / "pre_run.json").read_text())
    seal = json.loads((q / "seal.json").read_text())
    cfg = pre["config"]
    assert cfg == json.loads((ROOT / "config.json").read_text())
    for name, expected in pre["source_sha256"].items():
        assert digest(ROOT / name) == expected, ("source changed", name)
    assert digest(q / "pre_run.json") == seal["pre_run_sha256"]
    assert digest(q / "frozen.json.gz") == seal["frozen_sha256"]
    assert pre["created_utc"] < seal["sealed_utc"]
    summary = json.loads((q / "summary.json").read_text())
    assert digest(q / "metrics.csv") == summary["metrics_sha256"]
    assert seal["sealed_utc"] <= summary["completed_utc"]
    with gzip.open(q / "frozen.json.gz", "rt") as f:
        objects = json.load(f)
    n = sum(cfg["counts"].values())
    assert len(objects) == seal["functions"] == n
    assert len({tuple(o["task"]["identity"]) for o in objects}) == n
    with (q / "metrics.csv").open() as f:
        raw_rows = list(csv.DictReader(f))
    by_row = {(r["condition"], int(r["index"]), r["layout"], r["policy"]): r for r in raw_rows}
    assert len(raw_rows) == len(by_row) == 4 * n
    max_difference = 0.
    counts = dict(fits=0, initializations_ls=0, residual_calls=0, jacobian_calls=0,
                  selections=0, gates=0, rows=0, roundoff_equivalent_selection=0)
    recomputed = []
    harm_examples = []
    for o in objects:
        t = o["task"]
        check_task_manifest(t, cfg)
        data, mu, sd = all_data(t, cfg)
        assert abs(o["normalization"]["mu"] - mu) < TOL
        assert abs(o["normalization"]["sd"] - sd) < TOL
        assert all(p["num_threads"] == 1 for p in o["worker_blas"] if p["user_api"] == "blas")
        errors = {}
        for name, arm in o["arms"].items():
            fits = arm["fits"]
            assert len(fits) == cfg["fits_per_arm"]
            assert [f["id"] for f in fits] == list(range(24))
            assert [f["depth"] for f in fits] == ([3] * 24 if name == "direct" else [1] * 4 + [2] * 8 + [3] * 12)
            assert sum(arm["initialization"]["ls_by_columns"].values()) == cfg["initialization_ls_per_arm"]
            assert arm["cpu_seconds"] >= 0
            counts["initializations_ls"] += cfg["initialization_ls_per_arm"]
            errors[name] = {}
            for f in fits:
                counts["fits"] += 1
                p = np.asarray(f["p"])
                p0 = np.asarray(f["p0"])
                assert len(p) == len(p0) == 5 + 3 * (f["depth"] - 1)
                assert np.isfinite(p).all() and np.isfinite(p0).all()
                assert max(abs(p)) <= cfg["coefficient_bound"] + TOL
                assert max(abs(p0)) <= cfg["coefficient_bound"] + TOL
                assert 1 <= f["nfev"] <= cfg["max_nfev_per_fit"]
                assert f["measured_calls"]["residual"] == f["nfev"]
                assert f["measured_calls"]["jacobian"] == f["njev"]
                counts["residual_calls"] += f["nfev"]
                counts["jacobian_calls"] += f["njev"]
                err_train, err_old = error(p, data["train"]), error(p, data["interior"])
                max_difference = max(max_difference, float(np.max(np.abs(err_train - f["train"]))),
                                     float(np.max(np.abs(err_old - f["val"]))))
                initial_mse = error(p0, data["train"])[0] ** 2
                assert abs(initial_mse - f["initial_mse"]) < TOL * max(1., initial_mse)
                if f["depth"] == 3:
                    errors[name][f["id"]] = {key: error(p, value) for key, value in data.items()}
            old_best = min((f for f in fits if f["depth"] == 3), key=lambda f: (risk(f["val"], cfg), f["id"]))["id"]
            assert old_best == arm["selected"]
        for layout in ("interior", "mixed"):
            selections = o["choices"][layout]
            for name in ("direct", "staged_random"):
                saved = selections[name]
                choices = saved["candidate_validation"]
                assert [c["id"] for c in choices] == list(errors[name])
                for c in choices:
                    actual = errors[name][c["id"]][layout]
                    max_difference = max(max_difference, float(np.max(abs(actual - c["val"]))))
                    assert abs(c["risk"] - risk(c["val"], cfg)) < TOL
                original_best = min(choices, key=lambda c: (c["risk"], c["id"]))["id"]
                assert saved["selected"] == original_best
                independent_best = min(errors[name], key=lambda index: (risk(errors[name][index][layout], cfg), index))
                gap = risk(errors[name][original_best][layout], cfg) - risk(errors[name][independent_best][layout], cfg)
                assert gap < 1e-8
                counts["roundoff_equivalent_selection"] += int(original_best != independent_best)
                tr, va = errors[name][original_best]["train"], errors[name][original_best][layout]
                max_difference = max(max_difference, float(np.max(abs(tr - saved["selected_train"]))),
                                     float(np.max(abs(va - saved["selected_validation"]))))
                assert abs(saved["train_risk"] - risk(tr, cfg)) < 1e-7
                assert abs(saved["validation_risk"] - risk(va, cfg)) < 1e-7
                assert saved["selection_cpu_seconds"] >= 0
                counts["selections"] += 1
            staged_id = selections["staged_random"]["selected"]
            expected_gate = max(risk(errors["staged_random"][staged_id]["train"], cfg),
                                risk(errors["staged_random"][staged_id][layout], cfg)) <= cfg["acceptance_risk"]
            assert selections["strict_early"] == expected_gate
            counts["gates"] += 1
            for policy in ("direct", "strict"):
                early = policy == "strict" and expected_gate
                source = "staged_random" if early else "direct"
                selected_id = selections[source]["selected"]
                ee = errors[source][selected_id]
                pass_values = {"validation_pass": int(risk(ee[layout], cfg) <= 1),
                               "inner_pass": int(risk(ee["inner"], cfg) <= 1),
                               "outer_pass": int(risk(ee["outer"], cfg) <= 1)}
                inside = pass_values["validation_pass"] * pass_values["inner_pass"]
                full = inside * pass_values["outer_pass"]
                names = ["direct"] if policy == "direct" else ["staged_random"] + ([] if early else ["direct"])
                used = [f for name in names for f in o["arms"][name]["fits"]]
                costs = dict(nfev=sum(f["nfev"] for f in used), njev=sum(f["njev"] for f in used), fits=len(used),
                             ls_calls=sum(sum(o["arms"][name]["initialization"]["ls_by_columns"].values()) for name in names),
                             cap_hits=sum(f["status"] == 0 for f in used),
                             cpu_seconds=sum(o["arms"][name]["cpu_seconds"] + selections[name]["selection_cpu_seconds"] for name in names))
                row = by_row[t["condition"], t["index"], layout, policy]
                fields = dict(index=t["index"], parity=t["index"] % 2, early=int(early), selected_fit=selected_id,
                              inside=inside, full=full, observations_per_policy=192, physical_observation_union=288,
                              **pass_values)
                for key, value in fields.items():
                    assert int(row[key]) == value, (t["condition"], t["index"], layout, policy, key)
                assert row["selected_source"] == source
                for key, value in costs.items():
                    assert abs(float(row[key]) - value) < TOL, key
                for name, dataset in (("train", "train"), ("validation", layout), ("inner", "inner"), ("outer", "outer")):
                    err = ee[dataset]
                    old = [float(row[name + "_rmse"]), float(row[name + "_max"])]
                    max_difference = max(max_difference, float(np.max(abs(err - old))))
                recomputed.append(dict(condition=t["condition"], layout=layout, policy=policy, **fields, **costs))
                counts["rows"] += 1
        mixed_direct = o["choices"]["mixed"]["direct"]
        if o["choices"]["mixed"]["strict_early"]:
            de = errors["direct"][mixed_direct["selected"]]
            se = errors["staged_random"][o["choices"]["mixed"]["staged_random"]["selected"]]
            if all(risk(de[key], cfg) <= 1 for key in ("mixed", "inner", "outer")) and not all(risk(se[key], cfg) <= 1 for key in ("mixed", "inner", "outer")):
                harm_examples.append(dict(condition=t["condition"], index=t["index"], direct_outer=de["outer"].tolist(),
                                          staged_outer=se["outer"].tolist()))
    assert max_difference < TOL
    assert counts["fits"] == 2 * cfg["fits_per_arm"] * n
    assert counts["initializations_ls"] == 2 * cfg["initialization_ls_per_arm"] * n
    assert counts["residual_calls"] == summary["residual_calls_physical"]
    assert counts["jacobian_calls"] == summary["jacobian_calls_physical"]
    for condition, ns in cfg["counts"].items():
        local = {(r["index"], r["layout"], r["policy"]): r for r in recomputed if r["condition"] == condition}
        for layout in ("interior", "mixed"):
            baseline = [local[i, layout, "direct"] for i in range(ns)]
            for policy in ("direct", "strict"):
                rows = [local[i, layout, policy] for i in range(ns)]
                ss = summary["conditions"][condition][layout][policy]
                for field in ("inside", "full", "early", "validation_pass", "inner_pass", "outer_pass"):
                    assert sum(r[field] for r in rows) == ss[field]
                harm = [int(a["full"] and not c["full"]) for a, c in zip(baseline, rows)]
                gain = [int(c["full"] and not a["full"]) for a, c in zip(baseline, rows)]
                assert sum(harm) == ss["harm"] and sum(gain) == ss["gain"]
                ends = []
                for parity in (0, 1):
                    k, nn = sum(harm[parity::2]), len(harm[parity::2])
                    lo, hi = cp(k, nn)
                    ends.append((lo, hi))
                    saved = ss["harm_strata"][parity]
                    assert saved["harm"] == k and saved["n"] == nn
                    assert abs(saved["lower"] - lo) < 1e-12 and abs(saved["upper"] - hi) < 1e-12
                assert np.max(abs(np.mean(ends, axis=0) - [ss["harm_lower"], ss["harm_upper"]])) < 1e-12
                for field, label in (("nfev", "residual_calls"), ("cpu_seconds", "cpu")):
                    calculated = resample_ratio(rows, baseline, field, cfg)
                    for key, value in calculated.items():
                        assert abs(value - ss[label][key]) < 1e-12, (label, key)
                for key, value in ss["totals"].items():
                    assert sum(r[key] for r in rows) == value
    s = summary["conditions"]["clean"]["mixed"]["strict"]
    success = s["harm_upper"] < cfg["harm_margin"] and s["residual_calls"]["p95"] < cfg["residual_call_ratio_margin"]
    failure = s["harm_lower"] > cfg["harm_margin"] or s["residual_calls"]["p05"] > cfg["residual_call_ratio_margin"]
    decision = "PASS" if success else "FAIL" if failure else "UNCERTAIN"
    assert summary["primary"]["decision"] == decision
    return dict(status="PASS", primary_scientific_decision=decision, counts=counts,
                maximum_prediction_metric_difference=max_difference,
                mixed_harm_examples=harm_examples,
                source_and_data_hashes_verified=True,
                full_task_manifest_recreated=True,
                validation_test_positions_disjoint=True,
                scope="All stored fit coefficients, initial error, train/validation metrics, selections, gates, evaluation rows, costs, CP and bootstrap. Does not replay optimizer paths or every initialization bank.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, required=True)
    args = parser.parse_args()
    with threadpool_limits(limits=1, user_api="blas"):
        output = verify(args.results)
    print(json.dumps(output, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
