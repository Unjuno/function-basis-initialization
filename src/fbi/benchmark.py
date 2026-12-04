"""Two-stage benchmark. Development freezes a selector before holdout fitting."""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import platform
import subprocess
import sys
import time
from contextlib import redirect_stdout
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .model import RECIPES, PARAMETER_NAMES, forward, initialize, train
from .tasks import (choose_recipe, describe_training, fit_selector,
                    make_manifest, task_data)

FIELDS = ["task_id", "family", "split", "recipe", "seed", "train_nmse",
          "validation_nmse", "test_nmse", "initial_train_nmse",
          "train_curve_mean", "status"]


def canonical_bytes(value) -> bytes:
    return json.dumps(value, sort_keys=True, ensure_ascii=False,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")


def digest(value) -> str:
    return hashlib.sha256(canonical_bytes(value)).hexdigest()


def save_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def implementation_identity() -> dict:
    here = Path(__file__).resolve().parent
    hashes = {name: hashlib.sha256((here / name).read_bytes()).hexdigest()
              for name in ("model.py", "tasks.py", "benchmark.py")}
    return {"files": hashes, "sha256": digest(hashes)}


def environment() -> dict:
    cpu = {}
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        for line in cpuinfo.read_text().splitlines():
            if ":" in line:
                key, value = (p.strip() for p in line.split(":", 1))
                if key in ("model name", "cpu MHz") and key not in cpu:
                    cpu[key] = value
    buf = io.StringIO()
    with redirect_stdout(buf):
        np.show_config()
    try:
        revision = subprocess.check_output(["git", "rev-parse", "HEAD"],
                                           stderr=subprocess.DEVNULL, text=True).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        revision = None
    return {
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "python": sys.version, "numpy": np.__version__,
        "platform": platform.platform(), "processor": platform.processor(),
        "cpu": cpu, "visible_cpu_count": os.cpu_count(), "device": "CPU",
        "dtype": "float64", "git_commit": revision,
        "implementation": implementation_identity(),
        "thread_settings": {k: os.environ.get(k) for k in (
            "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")},
        "numpy_config": buf.getvalue(),
        "timing_note": "Shared-host CPU wall times; clock reported by /proc, not locked or independently measured.",
    }


def validate_config(config: dict) -> None:
    if len(set(config["recipes"])) != len(config["recipes"]) or not set(config["recipes"]) <= set(RECIPES):
        raise ValueError("recipes must be unique known recipes")
    if len(set(config["initialization_seeds"])) != len(config["initialization_seeds"]):
        raise ValueError("initialization seeds must be unique")
    for name in ("width", "steps", "n_train", "n_validation", "n_test",
                 "development_per_family", "holdout_per_family", "selector_neighbors"):
        if not isinstance(config[name], int) or config[name] <= 0:
            raise ValueError(f"{name} must be a positive integer")
    if config["selector_neighbors"] > len(config["families"]) * config["development_per_family"]:
        raise ValueError("more neighbors than development functions")
    if config["width"] % 2 and any(x.startswith("mixed_") for x in config["recipes"]):
        raise ValueError("mixed recipes need even width")
    if config["learning_rate"] <= 0 or config["error_floor"] <= 0:
        raise ValueError("learning rate and numerical floor must be positive")
    if max(config["checkpoints"]) > config["steps"]:
        raise ValueError("checkpoint exceeds training budget")


def fit_task(params, codes, data, config):
    """Retry isolated runs only after numerical divergence of a batch.

    A diverged run receives the predeclared penalty and its initial snapshot;
    it is never deleted. Its status tells consumers that final parameters do
    not represent a successful trained model. Programming errors propagate.
    """
    kwargs = {"steps": config["steps"], "learning_rate": config["learning_rate"],
              "checkpoints": config["checkpoints"]}
    run_count = len(codes)
    start = time.perf_counter()
    try:
        result = train(params, codes, data["train_x"], data["train_y"], **kwargs)
        return result, ["ok"] * run_count, time.perf_counter() - start, []
    except FloatingPointError as batch_error:
        from .model import TrainingResult, copy_parameters
        current = copy_parameters(params)
        histories = np.full((config["steps"] + 1, run_count), config["divergence_penalty"])
        snapshots = {s: copy_parameters(params) for s in config["checkpoints"]}
        status = ["diverged"] * run_count
        errors = [{"run": "batch", "reason": str(batch_error)}]
        for i in range(run_count):
            isolated = {key: value[i:i+1].copy() for key, value in params.items()}
            try:
                single = train(isolated, codes[i:i+1], data["train_x"], data["train_y"], **kwargs)
                histories[:, i] = single.losses[:, 0]
                for key in PARAMETER_NAMES:
                    current[key][i] = single.final_params[key][0]
                    for step in snapshots:
                        snapshots[step][key][i] = single.checkpoint_params[step][key][0]
                status[i] = "ok"
            except FloatingPointError as error:
                errors.append({"run": i, "reason": str(error)})
        result = TrainingResult(copy_parameters(params), current, histories,
                                np.array(config["checkpoints"]), snapshots)
        return result, status, time.perf_counter() - start, errors


def run(config_path: Path, output: Path, phase: str) -> dict:
    config = json.loads(config_path.read_text())
    validate_config(config)
    config_hash = digest(config)
    source = implementation_identity()
    manifest = make_manifest(config)
    phase_dir = output / phase
    if phase_dir.exists():
        raise FileExistsError(f"Refusing to overwrite {phase_dir}; use a fresh output directory")
    if (output / "config.json").exists():
        if digest(json.loads((output / "config.json").read_text())) != config_hash:
            raise ValueError("existing experiment configuration differs")
        if digest(json.loads((output / "manifest.json").read_text())) != digest(manifest):
            raise ValueError("existing task manifest differs")
    selector = None
    if phase == "holdout":
        selector = json.loads((output / "selector.json").read_text())
        development_receipt = json.loads((output / "development" / "completion.json").read_text())
        if development_receipt["selector_sha256"] != digest(selector):
            raise ValueError("selector changed after development completion")
        if selector["config_sha256"] != config_hash or selector["implementation_sha256"] != source["sha256"]:
            raise ValueError("configuration or numerical source changed after selector freeze")
        if selector["manifest_sha256"] != digest(manifest):
            raise ValueError("manifest changed after selector freeze")
    output.mkdir(parents=True, exist_ok=True)
    phase_dir.mkdir()
    (phase_dir / "arrays").mkdir()
    if phase == "development":
        save_json(output / "config.json", config)
        save_json(output / "manifest.json", manifest)
    env = environment()
    save_json(phase_dir / "environment.json", env)
    recipes, seeds = config["recipes"], config["initialization_seeds"]
    names = [name for name in recipes for _ in seeds]
    expanded_seeds = seeds * len(recipes)
    tasks = [t for t in manifest if t["split"] == phase]
    features, errors, choices, timings, failures = [], [], {}, [], []
    reference_rows = []
    all_rows = []
    for task_number, task in enumerate(tasks, start=1):
        task_start = time.perf_counter()
        data = task_data(task, config)
        desc_start = time.perf_counter()
        feature, spectrum = describe_training(data["train_x"], data["train_y"])
        descriptor_seconds = time.perf_counter() - desc_start
        features.append(feature)
        # Choice is made before any candidate is trained on the holdout function.
        if selector is not None:
            selection_start = time.perf_counter()
            selected = choose_recipe(selector, feature)
            choices[task["task_id"]] = {
                "feature_selected": selected,
                "global": selector["global_recipe"],
                "global_unconditional": selector["global_unconditional_recipe"],
                "training_features": feature.tolist(),
            }
            selection_seconds = time.perf_counter() - selection_start
            save_json(phase_dir / "choices.json", choices)
        else:
            selection_seconds = 0.0
        init_start = time.perf_counter()
        params, codes = initialize(names, expanded_seeds, config["width"], data["train_x"], spectrum)
        initialization_seconds = time.perf_counter() - init_start
        result, statuses, training_seconds, task_failures = fit_task(params, codes, data, config)
        failures.extend({"task_id": task["task_id"], **f} for f in task_failures)
        eval_start = time.perf_counter()
        val_predictions = forward(result.final_params, codes, data["validation_x"])
        val_errors = np.mean((val_predictions - data["validation_y"]) ** 2, axis=1)
        test_errors = None
        test_predictions = None
        if phase == "holdout":
            test_predictions = forward(result.final_params, codes, data["test_x"])
            test_errors = np.mean((test_predictions - data["test_y"]) ** 2, axis=1)
        for index, status in enumerate(statuses):
            if (status != "ok" or not np.isfinite(val_errors[index]) or
                    (test_errors is not None and not np.isfinite(test_errors[index]))):
                if status == "ok":
                    failures.append({"task_id": task["task_id"], "run": index,
                                     "reason": "nonfinite validation or test prediction error"})
                statuses[index] = "diverged"
                val_errors[index] = config["divergence_penalty"]
                if test_errors is not None:
                    test_errors[index] = config["divergence_penalty"]
        matrix = val_errors.reshape(len(recipes), len(seeds))
        errors.append(matrix)
        if selector is not None:
            choices[task["task_id"]]["validation_search_by_seed"] = {
                str(seed): recipes[int(np.argmin(matrix[:, index]))]
                for index, seed in enumerate(seeds)
            }
        for index, (recipe, seed) in enumerate(zip(names, expanded_seeds)):
            row = {"task_id": task["task_id"], "family": task["family"], "split": phase,
                   "recipe": recipe, "seed": seed, "train_nmse": float(result.losses[-1, index]),
                   "validation_nmse": float(val_errors[index]),
                   "test_nmse": float(test_errors[index]) if test_errors is not None else "",
                   "initial_train_nmse": float(result.losses[0, index]),
                   "train_curve_mean": float(result.losses[:, index].mean()),
                   "status": statuses[index]}
            all_rows.append(row)
        # A non-neural sanity baseline; it has 128 sample values, not 97 neural parameters.
        reference_start = time.perf_counter()
        ref = {"task_id": task["task_id"], "family": task["family"]}
        for split in ("validation", "test"):
            ref[split + "_nmse"] = (float(np.mean((np.interp(data[split + "_x"],
                data["train_x"], data["train_y"]) - data[split + "_y"]) ** 2))
                if split != "test" or phase == "holdout" else "")
        reference_seconds = time.perf_counter() - reference_start
        reference_rows.append(ref)
        arrays = {**data, "activation_codes": codes, "training_losses": result.losses,
                  "features": feature, "spectral_frequencies": spectrum[0],
                  "spectral_probabilities": spectrum[1],
                  "run_recipes": np.asarray(names), "run_seeds": np.asarray(expanded_seeds)}
        for key in PARAMETER_NAMES:
            arrays["initial_" + key] = result.initial_params[key]
            arrays["final_" + key] = result.final_params[key]
            for step in result.checkpoint_steps:
                arrays[f"step{step}_" + key] = result.checkpoint_params[int(step)][key]
        arrays["validation_predictions"] = val_predictions
        if test_predictions is not None:
            arrays["test_predictions"] = test_predictions
        # Development test targets are never used in fitting or selecting recipes.
        # They remain in the synthetic data snapshot solely for reproducibility.
        np.savez_compressed(phase_dir / "arrays" / (task["task_id"] + ".npz"), **arrays)
        timing = {"task_id": task["task_id"], "descriptor_seconds": descriptor_seconds,
                  "selection_seconds": selection_seconds,
                  "initialization_seconds": initialization_seconds,
                  "training_seconds": training_seconds,
                  "evaluation_seconds": time.perf_counter() - eval_start,
                  "reference_seconds": reference_seconds,
                  "total_seconds": time.perf_counter() - task_start,
                  "parallel_runs_in_batch": len(names)}
        timings.append(timing)
        with (phase_dir / "metrics.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(all_rows)
        save_json(phase_dir / "task_timings.json", timings)
        save_json(phase_dir / "failures.json", failures)
        if selector is not None:
            save_json(phase_dir / "choices.json", choices)
        print(f"{phase} {task_number}/{len(tasks)} {task['task_id']} complete; "
              f"{timing['total_seconds']:.2f}s", flush=True)
    with (phase_dir / "reference_metrics.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["task_id", "family", "validation_nmse", "test_nmse"])
        writer.writeheader()
        writer.writerows(reference_rows)
    if phase == "development":
        selector = fit_selector(np.asarray(features), np.asarray(errors), recipes,
                                config["selector_neighbors"], config["error_floor"])
        selector.update({"config_sha256": config_hash, "manifest_sha256": digest(manifest),
                         "implementation_sha256": source["sha256"],
                         "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
                         "development_task_ids": [t["task_id"] for t in tasks]})
        save_json(output / "selector.json", selector)
    receipt = {"phase": phase, "completed_utc": datetime.now(timezone.utc).isoformat(),
               "functions": len(tasks), "fits": len(all_rows), "config_sha256": config_hash,
               "implementation": source, "manifest_sha256": digest(manifest),
               "selector_sha256": digest(selector),
               "failed_fits": sum(row["status"] != "ok" for row in all_rows),
               "total_seconds": sum(t["total_seconds"] for t in timings)}
    save_json(phase_dir / "completion.json", receipt)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--phase", choices=("development", "holdout"), required=True)
    args = parser.parse_args()
    print(json.dumps(run(args.config, args.output, args.phase), indent=2))


if __name__ == "__main__":
    main()
