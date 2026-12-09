"""Frozen, paired observation-design experiment; no evaluation labels in fitting."""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import os
import platform
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import nested_init as b
import numpy as np
import scipy
import threadpoolctl
from scipy.linalg import get_blas_funcs
from scipy.stats import beta
from threadpoolctl import threadpool_info, threadpool_limits

ROOT = Path(__file__).resolve().parent
CONFIG = json.loads((ROOT / "config.json").read_text())
LAYOUTS = ("interior", "mixed")
POLICIES = ("direct", "strict")
_WORKER_LIMIT = None


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save_json(path, obj):
    with Path(path).open("x", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")


def now():
    return datetime.now(timezone.utc).isoformat()


def pools():
    output = []
    for t in threadpool_info():
        output.append({**{k: t.get(k) for k in
                        ("user_api", "internal_api", "num_threads", "prefix",
                         "version", "threading_layer", "architecture")},
                       "library_basename": Path(t["filepath"]).name})
    return output


def worker_init():
    global _WORKER_LIMIT
    _WORKER_LIMIT = threadpool_limits(limits=1, user_api="blas")
    assert all(t["num_threads"] == 1 for t in threadpool_info()
               if t["user_api"] == "blas")


def environment():
    lines = Path("/proc/cpuinfo").read_text().splitlines() if Path("/proc/cpuinfo").exists() else []
    cpu = next((s.split(":", 1)[1].strip() for s in lines if s.startswith("model name")), "unavailable")
    clocks = [float(s.split(":", 1)[1]) for s in lines if s.startswith("cpu MHz")]
    quota = Path("/sys/fs/cgroup/cpu.max")
    numpy_blas = np.show_config(mode="dicts").get("Build Dependencies", {}).get("blas", {})
    scipy_blas = scipy.show_config(mode="dicts").get("Build Dependencies", {}).get("blas", {})
    return dict(python=sys.version, numpy=np.__version__, scipy=scipy.__version__,
                threadpoolctl=threadpoolctl.__version__, platform=platform.platform(),
                cpu=cpu, cpu_clock_mhz_snapshot_range=[min(clocks), max(clocks)] if clocks else None,
                cpu_clock_control="not fixed; snapshot only", cpu_quota=quota.read_text().strip() if quota.exists() else "unavailable",
                affinity_cpus=len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
                workers=CONFIG["workers"], float_dtype="float64", quantization="none",
                residual_batch_size=96, blas=pools(),
                numpy_blas_build={k: numpy_blas.get(k) for k in ("name", "version", "openblas configuration")},
                scipy_blas_build={k: scipy_blas.get(k) for k in ("name", "version", "openblas configuration", "has ilp64")},
                scipy_dgemm_integer_dtype=str(get_blas_funcs("gemm", dtype=np.float64).int_dtype))


def task(condition, index, root_seed=None):
    seed = CONFIG["root_seeds"][condition] if root_seed is None else root_seed
    t = b.make_task(seed, index)
    t["condition"] = condition
    if condition == "perturbed":
        t["extra_phase"] = float(b.stable_rng(t["identity"], "extra").uniform(-np.pi, np.pi))
    return t


def raw(t, x):
    y = b.target(t, x)
    if t["condition"] == "perturbed":
        y = y + CONFIG["perturbation_amplitude"] * np.sin(
            CONFIG["perturbation_frequency"] * x + t["extra_phase"])
    return y


def observation_positions(identity):
    x = -2 + 4 * (np.arange(96) + .5) / 96
    interior = np.sort(np.random.default_rng(np.random.SeedSequence(identity + [991])).uniform(-2, 2, 96))
    r = b.stable_rng(identity, "mixed_validation_positions")
    middle = r.uniform(-2, 2, 80)
    left = -4 + .25 * (np.arange(8) + r.uniform(0, 1, 8))
    right = 2 + .25 * (np.arange(8) + r.uniform(0, 1, 8))
    mixed = np.sort(np.r_[left, middle, right])
    sets = [x, interior, mixed]
    assert all(not np.intersect1d(a, c).size for j, a in enumerate(sets) for c in sets[j + 1:])
    assert len(np.unique(np.r_[x, interior, mixed])) == 288
    return x, {"interior": interior, "mixed": mixed}


def observations(t):
    x, positions = observation_positions(t["identity"])
    yy = raw(t, x)
    mu, sd = float(yy.mean()), float(yy.std())
    assert np.isfinite(mu) and np.isfinite(sd) and sd > 0
    train = (yy - mu) / sd
    validation = {name: dict(x=z, y=(raw(t, z) - mu) / sd) for name, z in positions.items()}
    if t["condition"] == "noise":
        train += b.stable_rng(t["identity"], "noise_train").normal(0, CONFIG["noise_sd"], len(x))
        for name, v in validation.items():
            v["y"] += b.stable_rng(t["identity"], "noise_val_" + name).normal(0, CONFIG["noise_sd"], len(v["x"]))
    return dict(x=x, y=train, validation=validation, mu=mu, sd=sd)


def evaluation_data(t, obs):
    # Called only after all fit records and selections have been sealed.
    xt = -2 + 4 * (np.arange(512) + .5) / 512
    xo = np.r_[np.linspace(-4, -2, 257)[:-1], np.linspace(2, 4, 257)[1:]]
    inputs = [obs["x"], *(v["x"] for v in obs["validation"].values())]
    assert all(not np.intersect1d(a, z).size for a in inputs for z in (xt, xo))
    assert not np.intersect1d(xt, xo).size
    return dict(inner=dict(x=xt, y=(raw(t, xt) - obs["mu"]) / obs["sd"]),
                outer=dict(x=xo, y=(raw(t, xo) - obs["mu"]) / obs["sd"]))


def select_for_layout(arm, validation, train):
    st = time.process_time()
    candidates = []
    for f in arm["fits"]:
        if f["depth"] == 3:
            val = b.errors(b.predict(f["p"], validation["x"]), validation["y"])
            candidates.append(dict(id=f["id"], val=val, risk=b.risk(val)))
    best = min(candidates, key=lambda f: (f["risk"], f["id"]))
    chosen = arm["fits"][best["id"]]
    tr = b.errors(b.predict(chosen["p"], train["x"]), train["y"])
    return dict(selected=best["id"], candidate_validation=candidates,
                selected_train=tr, selected_validation=best["val"],
                train_risk=b.risk(tr), validation_risk=best["risk"],
                selection_cpu_seconds=time.process_time() - st)


def strict_accept(selection):
    return bool(max(selection["train_risk"], selection["validation_risk"])
                <= CONFIG["acceptance_risk"])


def one(args):
    condition, index = args
    t = task(condition, index)
    d = observations(t)
    fitter_data = dict(x=d["x"], y=d["y"],
                       xv=d["validation"]["interior"]["x"], yv=d["validation"]["interior"]["y"])
    order = ["direct", "staged_random"] if (index // 2) % 2 == 0 else ["staged_random", "direct"]
    arms = {name: b.run_arm(name, t["identity"], fitter_data) for name in order}
    choices = {}
    for layout in LAYOUTS:
        selections = {name: select_for_layout(arms[name], d["validation"][layout], d)
                      for name in ("direct", "staged_random")}
        selections["strict_early"] = strict_accept(selections["staged_random"])
        choices[layout] = selections
    return dict(task=t, normalization=dict(mu=d["mu"], sd=d["sd"]), order=order,
                arms=arms, choices=choices, worker_blas=pools())


def cost_record(o, layout, policy):
    early = policy == "strict" and o["choices"][layout]["strict_early"]
    names = ["direct"] if policy == "direct" else ["staged_random"] + ([] if early else ["direct"])
    fits = [f for name in names for f in o["arms"][name]["fits"]]
    return dict(nfev=sum(f["nfev"] for f in fits), njev=sum(f["njev"] for f in fits),
                fits=len(fits), ls_calls=sum(sum(o["arms"][name]["initialization"]["ls_by_columns"].values()) for name in names),
                cap_hits=sum(f["status"] == 0 for f in fits),
                cpu_seconds=sum(o["arms"][name]["cpu_seconds"] +
                                o["choices"][layout][name]["selection_cpu_seconds"] for name in names))


def evaluate(o):
    t = o["task"]
    d = observations(t)
    ev = evaluation_data(t, d)
    rows = []
    for layout in LAYOUTS:
        for policy in POLICIES:
            early = policy == "strict" and o["choices"][layout]["strict_early"]
            source = "staged_random" if early else "direct"
            sel = o["choices"][layout][source]["selected"]
            f = o["arms"][source]["fits"][sel]
            data = {"train": dict(x=d["x"], y=d["y"]), "validation": d["validation"][layout], **ev}
            errors = {name: b.errors(b.predict(f["p"], v["x"]), v["y"]) for name, v in data.items()}
            inside = b.risk(errors["validation"]) <= 1 and b.risk(errors["inner"]) <= 1
            passed = inside and b.risk(errors["outer"]) <= 1
            rows.append(dict(condition=t["condition"], index=t["index"], parity=t["index"] % 2,
                             layout=layout, policy=policy, early=int(early), selected_source=source,
                             selected_fit=sel, inside=int(inside), full=int(passed),
                             validation_pass=int(b.risk(errors["validation"]) <= 1),
                             inner_pass=int(b.risk(errors["inner"]) <= 1),
                             outer_pass=int(b.risk(errors["outer"]) <= 1),
                             observations_per_policy=192, physical_observation_union=288,
                             **cost_record(o, layout, policy),
                             **{name + "_" + metric: value for name, pair in errors.items()
                                for metric, value in zip(("rmse", "max"), pair)}))
    return rows


def cp_interval(k, n):
    lo = 0. if k == 0 else float(beta.ppf(.025, k, n - k + 1))
    hi = 1. if k == n else float(beta.ppf(.975, k + 1, n - k))
    return lo, hi


def bootstrap_ratios(rows, direct, key):
    rng = np.random.default_rng(CONFIG["bootstrap_seed"])
    samples = np.zeros((CONFIG["bootstrap_draws"], 2))
    for parity in (0, 1):
        ids = range(parity, len(rows), 2)
        a = np.array([[rows[i][key], direct[i][key]] for i in ids], dtype=float)
        indices = rng.integers(0, len(a), size=(CONFIG["bootstrap_draws"], len(a)))
        samples += a[indices].mean(1) / 2
    v = samples[:, 0] / samples[:, 1]
    return dict(ratio=sum(r[key] for r in rows) / sum(r[key] for r in direct),
                p05=float(np.percentile(v, 5)), p95=float(np.percentile(v, 95)))


def summarize(rows):
    result = dict(experiment=CONFIG["experiment"], conditions={},
                  endpoint="finite validation + inner + outer sample pass; no uniform guarantee",
                  cost_endpoint="residual evaluation counts, not FLOPs or runtime",
                  physical=dict(functions=240, nonlinear_fits=11520, initialization_ls_calls=583680,
                                observation_labels_per_function=288, total_observation_labels=69120))
    for condition, n in CONFIG["counts"].items():
        by = {(int(r["index"]), r["layout"], r["policy"]): r for r in rows if r["condition"] == condition}
        result["conditions"][condition] = {}
        for layout in LAYOUTS:
            direct = [by[i, layout, "direct"] for i in range(n)]
            result["conditions"][condition][layout] = {}
            for policy in POLICIES:
                rr = [by[i, layout, policy] for i in range(n)]
                harm = [int(a["full"] and not c["full"]) for a, c in zip(direct, rr)]
                gain = [int(c["full"] and not a["full"]) for a, c in zip(direct, rr)]
                strata = []
                for parity in (0, 1):
                    k, ns = sum(harm[parity::2]), len(harm[parity::2])
                    lo, hi = cp_interval(k, ns)
                    strata.append(dict(parity=parity, n=ns, harm=k, lower=lo, upper=hi))
                stats = dict(n=n, inside=sum(r["inside"] for r in rr), full=sum(r["full"] for r in rr),
                             validation_pass=sum(r["validation_pass"] for r in rr),
                             inner_pass=sum(r["inner_pass"] for r in rr),
                             outer_pass=sum(r["outer_pass"] for r in rr),
                             early=sum(r["early"] for r in rr), harm=sum(harm), gain=sum(gain),
                             harm_strata=strata, harm_lower=float(np.mean([z["lower"] for z in strata])),
                             harm_upper=float(np.mean([z["upper"] for z in strata])),
                             residual_calls=bootstrap_ratios(rr, direct, "nfev"),
                             cpu=bootstrap_ratios(rr, direct, "cpu_seconds"),
                             totals={key: sum(r[key] for r in rr) for key in ("nfev", "njev", "fits", "ls_calls", "cap_hits")},
                             cpu_seconds_quantiles=dict(zip(("min", "q25", "median", "q75", "max"),
                                                            np.percentile([r["cpu_seconds"] for r in rr], [0, 25, 50, 75, 100]).tolist())),
                             inner_rmse_quantiles=np.percentile([r["inner_rmse"] for r in rr], [0, 25, 50, 75, 100]).tolist(),
                             outer_rmse_quantiles=np.percentile([r["outer_rmse"] for r in rr], [0, 25, 50, 75, 100]).tolist())
                result["conditions"][condition][layout][policy] = stats
    z = result["conditions"]["clean"]["mixed"]["strict"]
    passed = z["harm_upper"] < CONFIG["harm_margin"] and z["residual_calls"]["p95"] < CONFIG["residual_call_ratio_margin"]
    failed = z["harm_lower"] > CONFIG["harm_margin"] or z["residual_calls"]["p05"] > CONFIG["residual_call_ratio_margin"]
    result["primary"] = dict(decision="PASS" if passed else "FAIL" if failed else "UNCERTAIN",
                             condition="clean", layout="mixed", contrast="strict versus direct",
                             harm_margin=CONFIG["harm_margin"], residual_call_ratio_margin=CONFIG["residual_call_ratio_margin"],
                             harm_upper=z["harm_upper"], harm_lower=z["harm_lower"], residual_calls=z["residual_calls"])
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", type=Path, required=True, help="A new output directory; never overwritten")
    args = ap.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    st = time.perf_counter()
    with threadpool_limits(limits=1, user_api="blas"):
        assert all(t["num_threads"] == 1 for t in threadpool_info() if t["user_api"] == "blas")
        assert b.MAX_NFEV == CONFIG["max_nfev_per_fit"] and b.BOUND == CONFIG["coefficient_bound"]
        assert tuple(b.THRESHOLDS) == (CONFIG["rmse_threshold"], CONFIG["max_error_threshold"])
        numeric_checks = b.checks()
        sources = {p: sha(ROOT / p) for p in ("nested_init.py", "run.py", "config.json", "protocol.md", "requirements-lock.txt", "test_guarded.py")}
        save_json(output / "pre_run.json", dict(created_utc=now(), config=CONFIG, source_sha256=sources,
                                                environment=environment(), numeric_checks=numeric_checks,
                                                source_base_commit="0391adff276f3a02824a63ae3cd8db3347aed9ce",
                                                registration_scope="local freeze only; no external timestamp"))
        jobs = [(condition, j) for condition, n in CONFIG["counts"].items() for j in range(n)]
        objects = []
        with ProcessPoolExecutor(max_workers=CONFIG["workers"], initializer=worker_init) as pool:
            for j, obj in enumerate(pool.map(one, jobs), 1):
                objects.append(obj)
                if j % 16 == 0:
                    print(json.dumps(dict(fitted=j, total=len(jobs), elapsed_seconds=round(time.perf_counter() - st, 3))), flush=True)
        with gzip.open(output / "frozen.json.gz", "xt", compresslevel=6, encoding="utf-8") as f:
            json.dump(objects, f, separators=(",", ":"), allow_nan=False)
        save_json(output / "seal.json", dict(sealed_utc=now(), frozen_sha256=sha(output / "frozen.json.gz"),
                                             pre_run_sha256=sha(output / "pre_run.json"), functions=len(objects),
                                             elapsed_before_evaluation_seconds=time.perf_counter() - st))
        # Read the sealed bytes back before creating held-out evaluation labels.
        with gzip.open(output / "frozen.json.gz", "rt", encoding="utf-8") as f:
            sealed = json.load(f)
        rows = [r for obj in sealed for r in evaluate(obj)]
        with (output / "metrics.csv").open("x", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        summary = summarize(rows)
        summary.update(metrics_sha256=sha(output / "metrics.csv"), completed_utc=now(),
                       wall_seconds=time.perf_counter() - st,
                       cap_hits_physical=sum(f["status"] == 0 for o in sealed for arm in o["arms"].values() for f in arm["fits"]),
                       residual_calls_physical=sum(f["nfev"] for o in sealed for arm in o["arms"].values() for f in arm["fits"]),
                       jacobian_calls_physical=sum(f["njev"] for o in sealed for arm in o["arms"].values() for f in arm["fits"]))
        save_json(output / "summary.json", summary)
        print(json.dumps(summary["primary"], indent=2), flush=True)


if __name__ == "__main__":
    main()
