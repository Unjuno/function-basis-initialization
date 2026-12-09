"""Independent audit of frozen nested-phase initialization experiments.

Does not import nested_init or the prior grammar implementation.  Rebuilds the
teacher, observations, model predictions, scores and bootstrap from specifications.
This is a frozen-record audit, not an independent optimizer re-fit.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def teacher_parameters(seed, j):
    """Reproduce the historical generator draw order without importing it."""
    identity = [int(seed), 2, int(j)]
    r = np.random.default_rng(np.random.SeedSequence(identity))
    values = dict(identity=identity, index=int(j), family="nested_phase")
    values["w"] = float(r.uniform(1.6, 6.4))
    values["p"] = float(r.uniform(-1, 1))
    values["m"] = float(r.uniform(.8, 2.5))
    values["q"] = float(r.uniform(-1, 1))
    values["d"] = float(r.uniform(.4, 1.5))
    values["m2"] = float(r.uniform(.8, 2.8))
    values["q2"] = float(r.uniform(-1, 1))
    values["d2"] = float(r.uniform(.35, 1.3))
    values["g"] = float(r.uniform(2, 6))
    values["c"] = float(r.uniform(-.6, .6))
    values["g2"] = float(r.uniform(1.1, 2.8))
    values["c2"] = float(r.uniform(-.6, .6))
    values["b"] = float(r.uniform(.5, 1.5))
    values["l"] = float(r.choice([-1, 1]) * r.uniform(.15, .45)) if j % 2 else 0.
    values["jump"] = float(r.uniform(-.4, .4))
    values["height"] = float(r.choice([-1, 1]) * r.uniform(.8, 1.4))
    return values


def teacher_response(t, x):
    innermost = np.sin(t["m2"] * x + t["q2"])
    middle = np.sin(t["m"] * x + t["q"] + t["d2"] * innermost)
    outer = np.sin(t["w"] * x + t["p"] + t["d"] * middle)
    return outer + t["l"] * x


def observations(t):
    train = -2. + (np.arange(96) + .5) / 24.
    val = np.sort(np.random.default_rng(np.random.SeedSequence(t["identity"] + [991])).uniform(-2., 2., 96))
    test = -2. + (np.arange(512) + .5) / 128.
    outer = np.r_[np.linspace(-4., -2., 257)[:-1], np.linspace(2., 4., 257)[1:]]
    raw_train = teacher_response(t, train)
    mu = float(np.mean(raw_train))
    sd = float(np.std(raw_train))
    assert sd > 0 and np.isfinite(sd)
    for a, b in [(train, val), (train, test), (val, test)]:
        assert np.intersect1d(a, b).size == 0
    points = {"train": train, "val": val, "test": test, "outer": outer}
    values = {name: (teacher_response(t, x) - mu) / sd for name, x in points.items()}
    return points, values, mu, sd


def forward(p, depth, x):
    """Independent explicit composition, with no shared prediction code."""
    p = np.asarray(p, dtype=float)
    assert p.ndim == 1 and p.size == 3 * depth + 2 and depth in (1, 2, 3)
    if depth == 1:
        h = np.sin(p[0] * x + p[1])
    elif depth == 2:
        h = np.sin(p[2] * x + p[3] + p[4] * np.sin(p[0] * x + p[1]))
    else:
        inner = np.sin(p[0] * x + p[1])
        middle = np.sin(p[2] * x + p[3] + p[4] * inner)
        h = np.sin(p[5] * x + p[6] + p[7] * middle)
    return p[-3] * h + p[-2] * x + p[-1]


def error(y, target):
    residual = np.asarray(y) - np.asarray(target)
    return np.array([np.linalg.norm(residual) / np.sqrt(residual.size), np.linalg.norm(residual, ord=np.inf)])


def risk(e):
    return max(float(e[0]) / .01, float(e[1]) / .05)


def exact_coefficients(t, mu, sd):
    return np.array([t["m2"], t["q2"], t["m"], t["q"], t["d2"], t["w"], t["p"], t["d"], 1. / sd, t["l"] / sd, -mu / sd])


def paired_bootstrap(first, second, seed, n_boot=20000, threshold=.1):
    difference = np.asarray(first, dtype=float) - np.asarray(second, dtype=float)
    r = np.random.default_rng(seed)
    samples = difference[r.integers(0, len(difference), size=(n_boot, len(difference)))].mean(axis=1)
    interval = np.percentile(samples, [2.5, 97.5])
    return {
        "delta": float(difference.mean()),
        "ci95": interval.tolist(),
        "decision": "PASS" if interval[0] > threshold else "FAIL" if interval[1] < threshold else "UNCERTAIN",
    }


def stratified_contrast(rows, first, second, endpoint, seed, n_boot):
    """Independent paired, slope-parity stratified percentile bootstrap."""
    by = {(r["index"], r["arm"]): r for r in rows}
    r = np.random.default_rng(seed)
    estimates = []
    replicates = np.zeros(n_boot)
    first_only = second_only = 0
    for parity in (0, 1):
        ids = sorted({j for j, _ in by if j % 2 == parity})
        a = np.array([by[j, first][endpoint] for j in ids])
        b = np.array([by[j, second][endpoint] for j in ids])
        d = a - b
        estimates.append(d.mean())
        replicates += d[r.integers(len(ids), size=(n_boot, len(ids)))].mean(axis=1) / 2
        first_only += int(np.sum((a == 1) & (b == 0)))
        second_only += int(np.sum((b == 1) & (a == 0)))
    lo, hi = np.percentile(replicates, [2.5, 97.5])
    return dict(first=first, second=second, endpoint=endpoint,
                delta=float(np.mean(estimates)), ci95=[float(lo), float(hi)],
                threshold=.1, decision="PASS" if lo > .1 else "FAIL" if hi < .1 else "UNCERTAIN",
                discordant_first_only=first_only, discordant_second_only=second_only)


def hidden_response(q, x):
    """Initialization replay keeps the specified floating-point operation order."""
    q = np.asarray(q)
    h = np.sin(q[0] * x + q[1])
    for i in range(2, len(q), 3):
        h = np.sin(q[i] * x + q[i + 1] + q[i + 2] * h)
    return h


def replay_prediction(p, x):
    h = hidden_response(p[:-3], x)
    return np.column_stack((h, x, np.ones(len(x)))) @ np.asarray(p[-3:])


def random_stream(identity, *parts):
    payload = json.dumps([identity, *parts], separators=(",", ":")).encode()
    seed = int.from_bytes(hashlib.sha256(payload).digest()[:8], "little")
    return np.random.default_rng(seed)


class Replay:
    """Regenerate every unoptimized initial candidate from train observations."""
    def __init__(self, x, y):
        self.x, self.y = x, y
        self.ls_columns = {"2": 0, "3": 0, "4": 0}
        self.ls_depth = {"1": 0, "2": 0, "3": 0}
        self.clipped = self.deficient = self.next_id = 0

    def ls(self, a, y, depth):
        self.ls_columns[str(a.shape[1])] += 1
        self.ls_depth[str(depth)] += 1
        value, _, rank, _ = np.linalg.lstsq(a, y, rcond=1e-10)
        self.deficient += int(rank < a.shape[1])
        return value

    def clip(self, value):
        answer = np.clip(value, -19.999, 19.999)
        self.clipped += int(np.any(value != answer))
        return answer

    def candidate(self, p, depth, meta):
        p = np.asarray(p)
        prediction = replay_prediction(p, self.x)
        answer = dict(id=self.next_id, p=p, depth=depth, meta=meta,
                      prediction=prediction, mse=float(np.mean(np.square(prediction - self.y))))
        self.next_id += 1
        return answer

    def output_fit(self, q, depth, meta):
        h = hidden_response(q, self.x)
        a = np.column_stack((h, self.x, np.ones(len(self.x))))
        output = self.clip(self.ls(a, self.y, depth))
        return self.candidate(np.r_[q, output], depth, meta)

    def single(self):
        bank = []
        for freq in np.linspace(.6, 7., 64):
            x = self.x
            a = np.column_stack((np.sin(freq * x), np.cos(freq * x), x, np.ones(len(x))))
            z = self.ls(a, self.y, 1)
            amplitude = np.hypot(z[0], z[1])
            phase = np.arctan2(z[1], z[0])
            output = self.clip(np.array([amplitude, z[2], z[3]]))
            bank.append(self.candidate(np.r_[freq, phase, output], 1,
                                       dict(kind="spectral", frequency=float(freq))))
        return bank

    def raw_bank(self, identity):
        r = random_stream(identity, "direct")
        bank = []
        for _ in range(1216):
            q = [r.uniform(.6, 7.), r.uniform(-np.pi, np.pi)]
            for _ in range(2):
                q.extend([r.uniform(.6, 7.), r.uniform(-np.pi, np.pi), r.uniform(-1.6, 1.6)])
            bank.append(self.output_fit(q, 3, dict(kind="raw")))
        return bank

    def insert(self, parent, arm, identity, depth):
        p = parent["p"]
        old = p[:-3]
        def append_candidate(frequency, phase, coupling, meta):
            q = [frequency, phase, old[0], old[1], coupling, *old[2:]]
            bank.append(self.output_fit(q, depth, meta))
        bank = []
        if arm == "staged_random":
            r = random_stream(identity, arm, depth, parent["id"])
            for _ in range(96):
                frequency = r.uniform(.6, 7.)
                phase = r.uniform(-np.pi, np.pi)
                coupling = r.uniform(-1.6, 1.6)
                append_candidate(frequency, phase, coupling,
                    dict(kind="random_insert", parent=parent["id"], frequency=frequency,
                         phase=phase, coupling=coupling))
        elif arm == "staged_tangent":
            x = self.x
            residual = self.y - replay_prediction(p, x)
            z = old[0] * x + old[1]
            h = np.sin(z)
            sensitivity = np.cos(z)
            for i in range(2, len(old), 3):
                z = old[i] * x + old[i + 1] + old[i + 2] * h
                sensitivity *= old[i + 2] * np.cos(z)
                h = np.sin(z)
            sensitivity = p[-3] * sensitivity
            for frequency in np.linspace(.6, 7., 32):
                a = np.column_stack((sensitivity * np.sin(frequency * x), sensitivity * np.cos(frequency * x)))
                z = self.ls(a, residual, depth)
                magnitude = float(np.hypot(z[0], z[1]))
                phase = float(np.arctan2(z[1], z[0]))
                fallback = magnitude < 1e-6
                base = .25 if fallback else min(magnitude, 1.6)
                for scale in (.5, 1.):
                    coupling = base * scale
                    append_candidate(float(frequency), phase, coupling,
                        dict(kind="tangent", parent=parent["id"], frequency=float(frequency), phase=phase,
                             raw_coupling=magnitude, coupling=coupling, scale=scale, degenerate_fallback=fallback))
        else:
            raise AssertionError(arm)
        return bank


def choose_initial(bank, n, previous=()):
    used = {c["id"] for c in previous}
    ordered = sorted(bank, key=lambda c: (c["mse"], c["id"]))
    chosen = []
    for c in ordered:
        if c["id"] in used:
            continue
        valid = True
        for p in [*previous, *chosen]:
            distance = np.sqrt(np.mean(np.square(c["prediction"] - p["prediction"])))
            if distance < .05:
                valid = False
                break
        if valid:
            chosen.append(c)
            used.add(c["id"])
        if len(chosen) == n:
            return chosen
    for c in ordered:
        if c["id"] not in used:
            chosen.append(c)
            used.add(c["id"])
        if len(chosen) == n:
            return chosen
    raise AssertionError("Not enough candidate starts")


def audit_initializers(records):
    bank_count = candidate_count = ls_count = fit_starts = 0
    max_p0_difference = 0.
    for obj in records:
        t = teacher_parameters(obj["task"]["identity"][0], obj["task"]["index"])
        xx, yy, _, _ = observations(t)
        for name, arm in obj["arms"].items():
            replay = Replay(xx["train"], yy["train"])
            fits = arm["fits"]
            assert len(fits) == 24 and [f["id"] for f in fits] == list(range(24))
            if name == "direct":
                bank = replay.raw_bank(t["identity"])
                chosen = choose_initial(bank, 24)
                stages = [("direct", bank, chosen, fits)]
                assert [f["depth"] for f in fits] == [3] * 24
            else:
                bank = replay.single()
                chosen = choose_initial(bank, 4)
                stages = [("single", bank, chosen, fits[:4])]
                assert [f["depth"] for f in fits] == [1] * 4 + [2] * 8 + [3] * 12
                for depth, parents, new_fits in [(2, fits[:4], fits[4:12]), (3, fits[4:12], fits[12:])]:
                    banks = [replay.insert(p, name, t["identity"], depth) for p in parents]
                    flat = [c for b in banks for c in b]
                    chosen = [choose_initial(b, 1)[0] for b in banks]
                    chosen += choose_initial(flat, len(new_fits) - len(chosen), chosen)
                    stages.append((f"depth_{depth}", flat, chosen, new_fits))
            assert len(stages) == len(arm["initialization"]["banks"])
            for (label, bank, chosen, actual_fits), saved_bank in zip(stages, arm["initialization"]["banks"]):
                coefficient_hash = hashlib.sha256(np.asarray([c["p"] for c in bank], dtype="<f8").tobytes()).hexdigest()
                assert saved_bank["name"] == label and saved_bank["count"] == len(bank)
                assert coefficient_hash == saved_bank["coefficient_sha256"], (t["identity"], name, label, "bank hash")
                assert [c["id"] for c in chosen] == saved_bank["chosen_candidate_ids"]
                bank_count += 1
                candidate_count += len(bank)
                for c, f in zip(chosen, actual_fits):
                    assert c["id"] == f["candidate_id"] and c["depth"] == f["depth"]
                    difference = float(np.max(np.abs(c["p"] - f["p0"])))
                    max_p0_difference = max(max_p0_difference, difference)
                    assert np.allclose(c["p"], f["p0"], rtol=1e-12, atol=1e-12)
                    assert c["meta"] == f["initial_meta"]
                    assert np.isclose(c["mse"], f["initial_mse"], rtol=1e-12, atol=1e-12)
                    assert f["parent"] == c["meta"].get("parent")
                    assert f["measured_calls"] == {"residual": f["nfev"], "jacobian": f["njev"]}
                    assert f["cpu_seconds"] >= 0
                    fit_starts += 1
            initial = arm["initialization"]
            assert replay.ls_columns == initial["ls_by_columns"]
            assert replay.ls_depth == initial["ls_by_depth"]
            assert replay.clipped == initial["clipped_ls"]
            assert replay.deficient == initial["rank_deficient"]
            assert replay.next_id == initial["candidates"]
            assert sum(replay.ls_columns.values()) == 1216
            ls_count += sum(replay.ls_columns.values())
    return dict(initialization_banks_replayed=bank_count, initial_candidates_replayed=candidate_count,
                initial_ls_replayed=ls_count, fitted_starts_replayed=fit_starts,
                max_abs_initial_parameter_difference=max_p0_difference,
                all_initial_bank_hashes_match=True, initial_candidate_selections_match=True)


def audit_records(records, nfev_cap):
    """Core independent numerical audit; outer wrapper added once schema frozen."""
    seen = set()
    fit_count = selection_count = cap_hits = 0
    max_error_difference = max_exact_error = max_exact_parameter = 0.
    recomputed = []
    for obj in records:
        saved_task = obj["task"]
        seed, family_index, j = saved_task["identity"]
        assert family_index == 2
        t = teacher_parameters(seed, j)
        assert tuple(t["identity"]) not in seen
        seen.add(tuple(t["identity"]))
        for k, value in t.items():
            if k in saved_task:
                assert saved_task[k] == value, (saved_task["identity"], k)
        xx, yy, mu, sd = observations(t)
        assert np.isclose(obj["norm"]["mu"], mu, rtol=0, atol=1e-14)
        assert np.isclose(obj["norm"]["sd"], sd, rtol=0, atol=1e-14)
        exact = exact_coefficients(t, mu, sd)
        max_exact_parameter = max(max_exact_parameter, float(np.abs(exact).max()))
        for part in xx:
            max_exact_error = max(max_exact_error, float(np.abs(forward(exact, 3, xx[part]) - yy[part]).max()))
        for arm_name, arm in obj["arms"].items():
            fits = arm["fits"]
            ids = [f["id"] for f in fits]
            assert len(ids) == len(set(ids))
            by_id = {f["id"]: f for f in fits}
            scores = {}
            for f in fits:
                depth = f["depth"]
                for k in ("p", "p0"):
                    p = np.asarray(f[k])
                    assert p.size == 3 * depth + 2 and np.isfinite(p).all() and np.abs(p).max() <= 20 + 1e-10
                assert 0 < f["nfev"] <= nfev_cap
                assert 0 < f["njev"] <= f["nfev"]
                assert f["status"] in (0, 1, 2, 3, 4)
                assert f["seconds"] >= 0
                fit_count += 1
                cap_hits += int(f["status"] == 0)
                if f.get("parent") is not None:
                    parent = by_id[f["parent"]]
                    assert parent["depth"] == depth - 1 and parent["id"] < f["id"]
                all_metrics = {part: error(forward(f["p"], depth, xx[part]), yy[part]) for part in xx}
                for part in ("train", "val"):
                    difference = float(np.max(np.abs(all_metrics[part] - f[part])))
                    max_error_difference = max(max_error_difference, difference)
                    assert np.allclose(all_metrics[part], f[part], rtol=1e-10, atol=2e-12), (t["identity"], arm_name, f["id"], part)
                scores[f["id"]] = all_metrics
            finalists = [f for f in fits if f["depth"] == 3]
            # Reproduce the algorithm's ordering of its recorded validation
            # metrics, after those metrics have independently been checked.
            # A different floating-point accumulation order can otherwise
            # reverse two numerically exact fits at approximately 1e-16.
            chosen = min(finalists, key=lambda f: (risk(f["val"]), f["id"]))
            assert chosen["id"] == arm["selected"]
            selection_count += 1
            e = scores[chosen["id"]]
            passed = int(risk(e["val"]) <= 1 and risk(e["test"]) <= 1)
            result = {"identity": t["identity"], "index": j, "task": saved_task["id"], "arm": arm_name, "selected": chosen["id"], "passed": passed, "outer_pass": int(passed and risk(e["outer"]) <= 1), "nfev": sum(f["nfev"] for f in fits), "njev": sum(f["njev"] for f in fits), "cap_hits": sum(f["status"] == 0 for f in fits), "fits": len(fits)}
            for part, values in e.items():
                result[part + "_rmse"] = float(values[0])
                result[part + "_max"] = float(values[1])
            recomputed.append(result)
    assert max_exact_parameter <= 20 and max_exact_error < 2e-12
    return recomputed, {
        "status": "PASS", "n_functions": len(seen), "fits_recomputed": fit_count,
        "selections_recomputed": selection_count, "cap_hits": cap_hits,
        "max_abs_metric_difference": max_error_difference,
        "max_exact_grid_error": max_exact_error,
        "max_exact_coefficient": max_exact_parameter,
        "independent_teacher_generator": True, "independent_forward": True,
        "independent_refit": False,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=("development", "confirm"), required=True)
    args = ap.parse_args()
    started = time.perf_counter()
    out = ROOT / f"results_{args.phase}"
    pre = json.loads((out / "pre_run.json").read_text())
    seal = json.loads((out / "seal.json").read_text())
    summary = json.loads((out / "summary.json").read_text())
    protocol = ROOT / ("development_plan.md" if args.phase == "development" else "protocol.md")
    assert sha(ROOT / "nested_init.py") == pre["code_sha256"]
    assert sha(protocol) == pre["protocol_sha256"]
    assert sha(out / "pre_run.json") == seal["pre_run_sha256"]
    assert sha(out / "frozen_fits.json.gz") == seal["fits_sha256"]
    assert sha(out / "metrics.csv") == summary["metrics_sha256"]
    assert pre["thresholds"] == [.01, .05]
    assert pre["budget"] == dict(ls_per_arm=1216, fits_per_arm=24, max_nfev_per_fit=80,
                                 level_fits=[4, 8, 12], single_grid=64, insert_grid=32)
    assert pre["bootstrap_seed"] == 83002 and pre["bootstrap_draws"] == 20000
    with gzip.open(out / "frozen_fits.json.gz", "rt") as f:
        records = json.load(f)
    assert len(records) == pre["n"] == summary["n"]
    assert [obj["task"]["identity"] for obj in records] == [[pre["seed"], 2, j] for j in range(pre["n"])]
    assert pre["seed"] == (202612083001 if args.phase == "development" else 202612083002)
    rows, audit = audit_records(records, pre["budget"]["max_nfev_per_fit"])
    audit.update(audit_initializers(records))
    with (out / "metrics.csv").open() as f:
        recorded_rows = list(csv.DictReader(f))
    recorded_by_key = {(int(r["index"]), r["arm"]): r for r in recorded_rows}
    assert len(recorded_rows) == len(recorded_by_key) == len(rows)
    fits_by_key = {(obj["task"]["index"], name): arm for obj in records for name, arm in obj["arms"].items()}
    md = audit["max_abs_metric_difference"]
    integer_fields = ("index", "selected", "passed", "outer_pass", "nfev", "njev", "cap_hits")
    metric_fields = [prefix + "_" + metric for prefix in ("val", "test", "outer") for metric in ("rmse", "max")]
    for r in rows:
        key = (r["index"], r["arm"])
        saved = recorded_by_key[key]
        arm = fits_by_key[key]
        assert saved["task"] == r["task"]
        for field in integer_fields:
            assert int(saved[field]) == r[field], (key, field)
        for field in metric_fields:
            error_difference = abs(float(saved[field]) - r[field])
            md = max(md, error_difference)
            assert np.isclose(float(saved[field]), r[field], rtol=1e-10, atol=2e-12), (key, field)
        for field in ("seconds", "cpu_seconds"):
            assert float(saved[field]) == arm[field]
        assert int(saved["ls_calls"]) == sum(arm["initialization"]["ls_by_columns"].values()) == 1216
        assert int(saved["clipped_ls"]) == arm["initialization"]["clipped_ls"]
        assert int(saved["rank_deficient_ls"]) == arm["initialization"]["rank_deficient"]
    for name, s in summary["arms"].items():
        rr = [r for r in rows if r["arm"] == name]
        assert s["n"] == len(rr)
        for key in ("passed", "outer_pass", "cap_hits"):
            assert s[key] == sum(r[key] for r in rr)
        for key in ("test_rmse", "outer_rmse", "nfev", "njev"):
            qs = np.percentile([r[key] for r in rr], [0, 25, 50, 75, 100])
            assert np.allclose(qs, s[key + "_quantiles"], rtol=1e-10, atol=2e-12)
        for key in ("seconds", "cpu_seconds"):
            qs = np.percentile([float(recorded_by_key[r["index"], name][key]) for r in rr], [0, 25, 50, 75, 100])
            assert np.array_equal(qs, s[key + "_quantiles"])
        for key, source in [("clipped_ls", "clipped_ls"), ("rank_deficient_ls", "rank_deficient_ls")]:
            assert s[key] == sum(int(recorded_by_key[r["index"], name][source]) for r in rr)
    comparisons = {
        "primary": ("staged_tangent", "direct", "passed"),
        "secondary_tangent_vs_random": ("staged_tangent", "staged_random", "passed"),
        "secondary_random_vs_direct": ("staged_random", "direct", "passed"),
        "secondary_outer": ("staged_tangent", "direct", "outer_pass"),
    }
    for label, (first, second, endpoint) in comparisons.items():
        expected = stratified_contrast(rows, first, second, endpoint, pre["bootstrap_seed"], pre["bootstrap_draws"])
        for key, value in expected.items():
            if isinstance(value, (float, list)):
                assert np.allclose(value, summary[label][key], rtol=1e-12, atol=1e-12)
            else:
                assert value == summary[label][key]
    assert summary["physical_fits"] == audit["fits_recomputed"]
    assert summary["physical_ls"] == audit["initial_ls_replayed"]
    assert np.isclose(summary["exact_representation"]["max_abs_coefficient"], audit["max_exact_coefficient"], atol=1e-12, rtol=1e-12)
    assert summary["exact_representation"]["max_abs_error"] < 2e-12
    audit.update(phase=args.phase, max_abs_metric_difference=md, hashes_match=True,
                 all_summary_statistics_recomputed=True, all_four_bootstrap_contrasts_recomputed=True,
                 measured_call_counters_consistent=True, verifier_sha256=sha(__file__),
                 audit_wall_seconds=time.perf_counter() - started)
    with (out / "verification.json").open("x") as f:
        json.dump(audit, f, indent=2, allow_nan=False)
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
