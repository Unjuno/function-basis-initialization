"""Independent frozen-record audit for the staged-to-direct cascade.

Imports only the separately written verifier.  Does not import cascade.py,
nested_init.py, or their generators, predictors, fitters, or summary routines.
"""
from __future__ import annotations

import csv
import gzip
import json
import math
import time
from pathlib import Path

import numpy as np

import verify as v

ROOT = Path(__file__).resolve().parent


def cp_upper(k, n, alpha=.025):
    """Invert the binomial CDF, independently of a beta-distribution ppf."""
    assert isinstance(k, int) and isinstance(n, int) and 0 <= k <= n and n > 0
    if k == n:
        return 1.
    lower, upper = k / n, 1.
    coefficients = [math.comb(n, j) for j in range(k + 1)]
    for _ in range(100):
        mid = (lower + upper) / 2
        cdf = math.fsum(c * mid**j * (1 - mid)**(n - j) for j, c in enumerate(coefficients))
        if cdf > alpha:
            lower = mid
        else:
            upper = mid
    return (lower + upper) / 2


def cpu_ratio_bootstrap(rows, seed, n_boot=20000):
    """Paired resampling within parity strata; ratio of equal-weight means."""
    by = {(r["index"], r["arm"]): r for r in rows}
    rng = np.random.default_rng(seed)
    baseline_draws = np.zeros(n_boot)
    cascade_draws = np.zeros(n_boot)
    baseline_means, cascade_means = [], []
    for parity in (0, 1):
        indices = sorted({j for j, _ in by if j % 2 == parity})
        b = np.array([by[j, "direct"]["cpu_seconds"] for j in indices])
        c = np.array([by[j, "cascade"]["cpu_seconds"] for j in indices])
        assert np.all(b > 0) and np.all(c > 0)
        draw_indices = rng.integers(0, len(indices), size=(n_boot, len(indices)))
        baseline_draws += b[draw_indices].mean(axis=1) / 2
        cascade_draws += c[draw_indices].mean(axis=1) / 2
        baseline_means.append(b.mean())
        cascade_means.append(c.mean())
    ratio_samples = cascade_draws / baseline_draws
    return dict(ratio=float(np.mean(cascade_means) / np.mean(baseline_means)),
                upper95=float(np.percentile(ratio_samples, 95)),
                ci95=np.percentile(ratio_samples, [2.5, 97.5]).tolist(),
                direct_mean_cpu=float(np.mean(baseline_means)),
                cascade_mean_cpu=float(np.mean(cascade_means)))


def flatten(records, component):
    answer = []
    for obj in records:
        if component == "baseline_direct":
            arm, label = obj[component], "direct"
        elif component == "staged_random":
            arm, label = obj["cascade"][component], "staged_random"
        elif component == "direct_fallback":
            arm, label = obj["cascade"][component], "direct"
            if arm is None:
                continue
        else:
            raise AssertionError(component)
        answer.append(dict(task=obj["task"], norm=obj["norm"], arms={label: arm}))
    return answer


def audit_components(records):
    numerical = {}
    bank_replays = {}
    component_rows = {}
    for part in ("baseline_direct", "staged_random", "direct_fallback"):
        records_part = flatten(records, part)
        if not records_part:
            assert part == "direct_fallback"
            numerical[part] = dict(fits_recomputed=0, selections_recomputed=0,
                                   max_abs_metric_difference=0., max_exact_grid_error=0., max_exact_coefficient=0.)
            bank_replays[part] = dict(initial_candidates_replayed=0, initialization_banks_replayed=0,
                                     initial_ls_replayed=0, max_abs_initial_parameter_difference=0.)
            component_rows[part] = {}
            continue
        rows, numerical[part] = v.audit_records(records_part, 80)
        bank_replays[part] = v.audit_initializers(records_part)
        component_rows[part] = {r["index"]: r for r in rows}
    rows = []
    early_count = fallback_count = harmful = false_accepts = 0
    max_repeated_parameter_difference = 0.
    for obj in records:
        index = obj["task"]["index"]
        cascade = obj["cascade"]
        baseline = obj["baseline_direct"]
        stage = cascade["staged_random"]
        selected_stage = next(f for f in stage["fits"] if f["id"] == stage["selected"])
        gate = v.risk(selected_stage["val"])
        assert gate == cascade["gate_validation_risk"]
        early = gate <= 1.
        assert early == cascade["early_accepted"]
        assert (cascade["direct_fallback"] is None) == early
        expected_order = ["direct", "cascade"] if (index // 2) % 2 == 0 else ["cascade", "direct"]
        assert obj["execution_order"] == expected_order
        source = "staged_random" if early else "direct_fallback"
        assert cascade["selected_source"] == source
        source_arm = cascade[source]
        assert source_arm["selected"] == cascade["selected_fit_id"]
        if early:
            early_count += 1
            assert obj["repeated_direct_max_abs_difference"] is None
        else:
            fallback_count += 1
            fallback = cascade["direct_fallback"]
            assert fallback["selected"] == baseline["selected"]
            assert len(fallback["fits"]) == len(baseline["fits"]) == 24
            for a, b in zip(baseline["fits"], fallback["fits"]):
                assert a["id"] == b["id"] and a["nfev"] == b["nfev"] and a["njev"] == b["njev"]
                assert a["candidate_id"] == b["candidate_id"]
                assert np.array_equal(a["p0"], b["p0"])
                delta = float(np.max(np.abs(np.asarray(a["p"]) - b["p"])))
                max_repeated_parameter_difference = max(max_repeated_parameter_difference, delta)
                assert np.allclose(a["p"], b["p"], rtol=1e-12, atol=1e-12)
            assert obj["repeated_direct_max_abs_difference"] == 0.
        active_arms = [stage] if early else [stage, cascade["direct_fallback"]]
        for field in ("seconds", "cpu_seconds"):
            component_time = sum(a[field] for a in active_arms)
            assert cascade["component_" + field] == component_time
            assert cascade[field] >= component_time - 1e-12
        baseline_row = dict(component_rows["baseline_direct"][index])
        baseline_row.update(arm="direct", seconds=baseline["seconds"], cpu_seconds=baseline["cpu_seconds"])
        cascade_row = dict(component_rows[source][index])
        cascade_row.update(arm="cascade", seconds=cascade["seconds"], cpu_seconds=cascade["cpu_seconds"])
        used_parts = [component_rows["staged_random"][index]]
        if not early:
            used_parts.append(component_rows["direct_fallback"][index])
        for field in ("nfev", "njev", "cap_hits", "fits"):
            cascade_row[field] = sum(r[field] for r in used_parts)
        harm = int(baseline_row["passed"] and not cascade_row["passed"])
        false_accept = int(early and not cascade_row["passed"])
        harmful += harm
        false_accepts += false_accept
        cascade_row.update(harm=harm, false_accept=false_accept, early_accepted=int(early))
        rows.extend([baseline_row, cascade_row])
    numerical_summary = dict(
        n_functions=len(records),
        physical_fits=sum(z["fits_recomputed"] for z in numerical.values()),
        component_selections_recomputed=sum(z["selections_recomputed"] for z in numerical.values()),
        initial_candidates_replayed=sum(z["initial_candidates_replayed"] for z in bank_replays.values()),
        initialization_banks_replayed=sum(z["initialization_banks_replayed"] for z in bank_replays.values()),
        initial_ls_replayed=sum(z["initial_ls_replayed"] for z in bank_replays.values()),
        max_abs_metric_difference=max(z["max_abs_metric_difference"] for z in numerical.values()),
        max_exact_grid_error=max(z["max_exact_grid_error"] for z in numerical.values()),
        max_exact_coefficient=max(z["max_exact_coefficient"] for z in numerical.values()),
        max_abs_initial_parameter_difference=max(z["max_abs_initial_parameter_difference"] for z in bank_replays.values()),
        max_baseline_fallback_parameter_difference=max_repeated_parameter_difference,
        early_accepts=early_count, fallbacks=fallback_count, harmful_cases=harmful,
        false_accepts=false_accepts, independent_teacher_generator=True, independent_forward=True,
        independently_replayed_initialization=True, independent_refit=False,
        all_initial_bank_hashes_match=True, validation_gate_and_source_selection_match=True,
    )
    return rows, numerical_summary


def expected_metrics(records, computed_rows):
    by = {(r["index"], r["arm"]): r for r in computed_rows}
    rows = []
    for obj in records:
        j = obj["task"]["index"]
        for name in ("direct", "cascade"):
            computed = by[j, name]
            early = int(name == "cascade" and obj["cascade"]["early_accepted"])
            if name == "direct":
                arms = [obj["baseline_direct"]]
                source = "direct"
                gate = None
            else:
                arms = [obj["cascade"]["staged_random"]]
                if not early:
                    arms.append(obj["cascade"]["direct_fallback"])
                source = obj["cascade"]["selected_source"]
                gate = obj["cascade"]["gate_validation_risk"]
            all_fits = [f for a in arms for f in a["fits"]]
            initializers = [a["initialization"] for a in arms]
            vp = int(computed["val_rmse"] <= .01 and computed["val_max"] <= .05)
            tp = int(computed["test_rmse"] <= .01 and computed["test_max"] <= .05)
            r = dict(task=computed["task"], index=j, parity=j % 2, arm=name,
                     selected_source=source, selected_fit_id=computed["selected"],
                     early_accepted=early, gate_validation_risk=gate,
                     val_pass=vp, test_pass=tp, passed=vp * tp, outer_pass=computed["outer_pass"],
                     false_early_accept_test=int(early and not tp),
                     false_early_accept_outer=int(early and not computed["outer_pass"]),
                     fits=len(all_fits), ls_calls=sum(sum(i["ls_by_columns"].values()) for i in initializers),
                     initial_candidates=sum(i["candidates"] for i in initializers),
                     nfev=sum(f["nfev"] for f in all_fits), njev=sum(f["njev"] for f in all_fits),
                     residual_calls=sum(f["measured_calls"]["residual"] for f in all_fits),
                     jacobian_calls=sum(f["measured_calls"]["jacobian"] for f in all_fits),
                     cap_hits=sum(f["status"] == 0 for f in all_fits),
                     clipped_ls=sum(i["clipped_ls"] for i in initializers),
                     rank_deficient_ls=sum(i["rank_deficient"] for i in initializers),
                     seconds=computed["seconds"], cpu_seconds=computed["cpu_seconds"])
            for prefix in ("val", "test", "outer"):
                for metric in ("rmse", "max"):
                    key = prefix + "_" + metric
                    r[key] = computed[key]
            rows.append(r)
    return rows


def audit_descriptive(rows, reported):
    assert reported["n"] == len(rows)
    fields = ("passed", "outer_pass", "early_accepted", "false_early_accept_test",
              "false_early_accept_outer", "fits", "ls_calls", "initial_candidates",
              "nfev", "njev", "residual_calls", "jacobian_calls", "cap_hits",
              "clipped_ls", "rank_deficient_ls")
    for key in fields:
        assert reported[key] == sum(r[key] for r in rows), key
    for key in ("test_rmse", "outer_rmse", "nfev", "njev", "seconds", "cpu_seconds"):
        values = [r[key] for r in rows]
        percentiles = np.percentile(values, [0, 25, 50, 75, 100])
        assert np.allclose(percentiles, reported[key + "_quantiles"], rtol=1e-10, atol=2e-12), key
        assert np.isclose(np.mean(values), reported[key + "_mean"], rtol=1e-10, atol=2e-12), key


def audit_primary(rows, primary):
    by = {(r["index"], r["arm"]): r for r in rows}
    harms = gains = 0
    upper_bounds = []
    observed_rates = []
    for parity, saved in enumerate(primary["harm"]["strata"]):
        indices = sorted({j for j, _ in by if j % 2 == parity})
        harmful = sum(int(by[j, "direct"]["passed"] and not by[j, "cascade"]["passed"]) for j in indices)
        helpful = sum(int(by[j, "cascade"]["passed"] and not by[j, "direct"]["passed"]) for j in indices)
        upper = cp_upper(harmful, len(indices))
        expected = dict(parity=parity, n=len(indices), harms=harmful, gains=helpful,
                        harm_rate=harmful / len(indices), clopper_pearson_upper_97_5=upper)
        for k, value in expected.items():
            assert np.isclose(saved[k], value, rtol=1e-12, atol=2e-12), (parity, k)
        harms += harmful
        gains += helpful
        upper_bounds.append(upper)
        observed_rates.append(harmful / len(indices))
    upper = float(np.mean(upper_bounds))
    assert primary["harm"]["n"] == len(rows) // 2
    assert primary["harm"]["count"] == harms and primary["harm"]["gain_count"] == gains
    assert np.isclose(primary["harm"]["observed_rate"], np.mean(observed_rates), atol=1e-12, rtol=1e-12)
    assert np.isclose(primary["harm"]["upper_95"], upper, atol=2e-12, rtol=1e-12)
    assert primary["harm"]["criterion_met"] == (upper < .05)
    assert primary["harm"]["limit"] == .05
    cpu = primary["cpu"]
    assert cpu["bootstrap_seed"] == 83003 and cpu["bootstrap_draws"] == 20000
    computed_cpu = cpu_ratio_bootstrap(rows, 83003, 20000)
    mapped = {"ratio_of_stratified_means": "ratio", "mean_cascade_seconds": "cascade_mean_cpu",
              "mean_direct_seconds": "direct_mean_cpu", "bootstrap_upper_95": "upper95",
              "bootstrap_ci95_two_sided": "ci95"}
    for saved_key, computed_key in mapped.items():
        assert np.allclose(cpu[saved_key], computed_cpu[computed_key], rtol=1e-12, atol=1e-12), saved_key
    ids = sorted({j for j, _ in by})
    individual = [by[j, "cascade"]["cpu_seconds"] / by[j, "direct"]["cpu_seconds"] for j in ids]
    assert np.isclose(np.mean(individual), cpu["individual_ratio_mean"], rtol=1e-12, atol=1e-12)
    assert np.allclose(np.percentile(individual, [0, 25, 50, 75, 100]), cpu["individual_ratio_quantiles"], rtol=1e-12, atol=1e-12)
    assert cpu["criterion_met"] == (computed_cpu["upper95"] < .8) and cpu["limit"] == .8
    expected_decision = "PASS" if upper < .05 and computed_cpu["upper95"] < .8 else "UNCERTAIN"
    assert primary["decision"] == expected_decision
    return dict(harm_count=harms, gains=gains, harm_upper95=upper,
                cpu_ratio=computed_cpu["ratio"], cpu_upper95=computed_cpu["upper95"],
                decision=expected_decision)


def main():
    started = time.perf_counter()
    out = ROOT / "results_cascade_v001"
    pre = json.loads((out / "pre_run.json").read_text())
    seal = json.loads((out / "seal.json").read_text())
    summary = json.loads((out / "summary.json").read_text())
    assert pre["experiment"] == "cascade-v001" and pre["seed"] == 202612083003 and pre["n"] == 192
    assert pre["thresholds"] == [.01, .05]
    assert pre["harm_limit"] == .05 and pre["cpu_ratio_limit"] == .8
    assert pre["bootstrap_seed"] == 83003 and pre["bootstrap_draws"] == 20000
    assert pre["gate"]["threshold"] == 1.
    assert pre["budget"] == dict(ls_per_component=1216, fits_per_component=24,
                                max_nfev_per_fit=80, cascade_components=[1, 2], baseline_components=1)
    expected_hashes = {"cascade_sha256": "cascade.py", "imported_nested_init_sha256": "nested_init.py",
                       "protocol_sha256": "cascade_protocol.md"}
    for key, filename in expected_hashes.items():
        assert pre["sources"][key] == v.sha(ROOT / filename), key
    assert seal["fits_sha256"] == v.sha(out / "frozen_fits.json.gz")
    assert seal["pre_run_sha256"] == v.sha(out / "pre_run.json")
    assert summary["metrics_sha256"] == v.sha(out / "metrics.csv")
    with gzip.open(out / "frozen_fits.json.gz", "rt") as f:
        records = json.load(f)
    assert len(records) == 192 == summary["n"] and summary["seed"] == 202612083003
    assert [r["task"]["identity"] for r in records] == [[202612083003, 2, j] for j in range(192)]
    raw_rows, audit = audit_components(records)
    rows = expected_metrics(records, raw_rows)
    with (out / "metrics.csv").open() as f:
        saved_rows = list(csv.DictReader(f))
    assert len(rows) == len(saved_rows) == 384
    by = {(int(r["index"]), r["arm"]): r for r in saved_rows}
    assert len(by) == len(saved_rows)
    md = audit["max_abs_metric_difference"]
    for r in rows:
        saved = by[r["index"], r["arm"]]
        assert set(r) == set(saved)
        for key, value in r.items():
            if value is None:
                assert saved[key] == ""
            elif isinstance(value, str):
                assert saved[key] == value
            elif isinstance(value, int):
                assert int(saved[key]) == value, (r["index"], r["arm"], key)
            else:
                assert np.isclose(float(saved[key]), value, atol=2e-12, rtol=1e-10), (r["index"], r["arm"], key)
                if key.endswith(("_rmse", "_max")):
                    md = max(md, abs(float(saved[key]) - value))
    for arm in ("direct", "cascade"):
        rr = [r for r in rows if r["arm"] == arm]
        audit_descriptive(rr, summary["arms"][arm])
        for parity in (0, 1):
            group = [r for r in rr if r["parity"] == parity]
            assert len(group) == 96
            audit_descriptive(group, summary["strata"][str(parity)][arm])
    primary = audit_primary(rows, summary["primary"])
    assert summary["physical_fits"] == audit["physical_fits"] == sum(r["fits"] for r in rows)
    assert summary["physical_ls"] == audit["initial_ls_replayed"] == sum(r["ls_calls"] for r in rows)
    assert summary["early_accepted"] == audit["early_accepts"]
    assert summary["fallback_count"] == summary["repeated_direct_cases"] == audit["fallbacks"]
    assert summary["repeated_direct_max_abs_difference"] == audit["max_baseline_fallback_parameter_difference"] == 0.
    assert summary["exact_representation"]["max_abs_error"] < 2e-12
    assert np.isclose(summary["exact_representation"]["max_abs_coefficient"], audit["max_exact_coefficient"], atol=1e-12, rtol=1e-12)
    audit.update(status="PASS", max_abs_metric_difference=md, hashes_match=True,
                 all_csv_fields_recomputed=True, all_summary_statistics_recomputed=True,
                 clopper_pearson_independent_binomial_cdf_inversion=True,
                 paired_stratified_cpu_bootstrap_recomputed=True,
                 primary_recomputed=primary, execution_order_balanced_in_strata=True,
                 component_time_accounting_matches=True,
                 verifier_sha256=v.sha(__file__), base_verifier_sha256=v.sha(ROOT / "verify.py"),
                 audit_wall_seconds=time.perf_counter() - started)
    with (out / "verification.json").open("x") as f:
        json.dump(audit, f, indent=2, allow_nan=False)
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
