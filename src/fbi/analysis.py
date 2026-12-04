"""Validate and summarize a completed pilot; never fit or rerun any model.

The single primary comparison is the training-observation selector against the
best development-selected fixed recipe. Initialization seeds are aggregated
within each function before a family-stratified function bootstrap is applied.
All finite failure penalties stay in the analysis. Incomplete, duplicated or
nonfinite input data is rejected instead of silently reducing the sample size.
"""

from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import tempfile
from typing import Any

import numpy as np


METRICS = (
    "train_nmse", "validation_nmse", "test_nmse", "initial_train_nmse",
    "train_curve_mean",
)
TIMINGS = ("training_seconds", "descriptor_seconds", "evaluation_seconds", "total_seconds")
METHODS = ("feature_selected", "global", "global_unconditional", "validation_search")
LABELS = {
    "feature_selected": "観測特徴による選択",
    "global": "開発データで選んだ固定レシピ（全候補）",
    "global_unconditional": "開発データで選んだ固定レシピ（spectralを除外）",
    "validation_search": "対象ごとの検証データ探索",
    "interpolation": "区分線形補間（非ニューラル参考）",
}


def _json(path: Path) -> Any:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def _rows(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None or len(reader.fieldnames) != len(set(reader.fieldnames)):
            raise ValueError(f"{path}: missing or duplicated CSV header")
        return list(reader)


def _finite(value: Any, context: str, *, positive: bool = False) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{context}: expected a finite number, got {value!r}") from exc
    if not np.isfinite(result) or (result <= 0 if positive else result < 0):
        qualifier = "positive" if positive else "nonnegative"
        raise ValueError(f"{context}: expected a finite {qualifier} number")
    return result


def _unique(values: Any, context: str) -> list:
    if not isinstance(values, list) or not values or len(set(values)) != len(values):
        raise ValueError(f"{context}: expected a nonempty list of unique values")
    return values


def _positive_integer(value: Any, context: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{context}: expected a positive integer")
    return value


def _validate_config(config: dict) -> None:
    if not isinstance(config, dict):
        raise ValueError("config.json must contain an object")
    for field in ("families", "recipes", "initialization_seeds"):
        _unique(config[field], field)
    for field in ("development_per_family", "holdout_per_family", "width", "steps",
                  "n_train", "n_validation", "n_test", "bootstrap_replicates"):
        _positive_integer(config[field], field)
    if any(not isinstance(x, str) or not x for x in config["families"] + config["recipes"]):
        raise ValueError("family and recipe names must be nonempty strings")
    if any(isinstance(x, bool) or not isinstance(x, int) or x < 0
           for x in config["initialization_seeds"]):
        raise ValueError("initialization_seeds must contain nonnegative integers")
    if (isinstance(config["bootstrap_seed"], bool)
            or not isinstance(config["bootstrap_seed"], int)
            or config["bootstrap_seed"] < 0):
        raise ValueError("bootstrap_seed must be a nonnegative integer")
    _finite(config["error_floor"], "error_floor", positive=True)
    threshold = _finite(config["practical_improvement"], "practical_improvement")
    if threshold >= 1:
        raise ValueError("practical_improvement must be below one")
    _finite(config["divergence_penalty"], "divergence_penalty", positive=True)


def _manifest(config: dict, manifest: Any) -> dict[str, dict]:
    if not isinstance(manifest, list) or not manifest:
        raise ValueError("manifest.json must contain a nonempty task list")
    tasks = {}
    for task in manifest:
        if not isinstance(task, dict):
            raise ValueError("every manifest task must be an object")
        task_id = task.get("task_id")
        if not isinstance(task_id, str) or not task_id or task_id in tasks:
            raise ValueError(f"invalid or duplicate manifest task_id: {task_id!r}")
        if task.get("family") not in config["families"]:
            raise ValueError(f"{task_id}: unknown family")
        if task.get("split") not in ("development", "holdout"):
            raise ValueError(f"{task_id}: unknown split")
        tasks[task_id] = task
    for split in ("development", "holdout"):
        for family in config["families"]:
            count = sum(t["split"] == split and t["family"] == family for t in tasks.values())
            expected = config[split + "_per_family"]
            if count != expected:
                raise ValueError(f"manifest {split}/{family}: expected {expected} tasks, got {count}")
    return tasks


def _metrics(path: Path, split: str, tasks: dict, config: dict) -> dict[tuple, dict]:
    expected = {
        (task_id, recipe, seed)
        for task_id, task in tasks.items() if task["split"] == split
        for recipe in config["recipes"] for seed in config["initialization_seeds"]
    }
    indexed = {}
    for row in _rows(path):
        if not {"task_id", "family", "split", "recipe", "seed", "status", *METRICS} <= row.keys():
            raise ValueError(f"{path}: required metric columns are missing")
        try:
            seed = int(row["seed"])
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{path}: seed is not an integer") from exc
        key = (row["task_id"], row["recipe"], seed)
        if key not in expected or key in indexed:
            raise ValueError(f"{path}: unexpected or duplicate cell {key}")
        task = tasks[row["task_id"]]
        if row["family"] != task["family"] or row["split"] != split:
            raise ValueError(f"{path}: task metadata mismatch for {key}")
        if not isinstance(row["status"], str) or not row["status"].strip():
            raise ValueError(f"{path}: missing status for {key}")
        parsed = dict(row, seed=seed)
        for metric in METRICS:
            if split == "development" and metric == "test_nmse":
                if row[metric] not in (None, ""):
                    raise ValueError(f"{path}: development test_nmse must be blank")
                parsed[metric] = None
            else:
                parsed[metric] = _finite(row[metric], f"{path}/{key}/{metric}")
        if row["status"] != "ok":
            penalty_metrics = ["validation_nmse"] + (["test_nmse"] if split == "holdout" else [])
            if any(parsed[metric] != config["divergence_penalty"] for metric in penalty_metrics):
                raise ValueError(f"{path}: non-ok cell {key} does not retain its configured penalty")
        indexed[key] = parsed
    missing = expected - indexed.keys()
    if missing:
        raise ValueError(f"{path}: {len(missing)} missing cells, including {sorted(missing)[:3]}")
    return indexed


def _references(path: Path, split: str, tasks: dict) -> dict[str, dict]:
    expected = {task_id for task_id, task in tasks.items() if task["split"] == split}
    result = {}
    for row in _rows(path):
        task_id = row.get("task_id")
        if task_id not in expected or task_id in result:
            raise ValueError(f"{path}: unknown or duplicated task {task_id!r}")
        if row.get("family") != tasks[task_id]["family"]:
            raise ValueError(f"{path}: family mismatch for {task_id}")
        parsed = dict(row)
        parsed["validation_nmse"] = _finite(row.get("validation_nmse"), f"{path}/{task_id}/validation")
        if split == "development":
            if row.get("test_nmse") not in (None, ""):
                raise ValueError(f"{path}: development reference test_nmse must be blank")
            parsed["test_nmse"] = None
        else:
            parsed["test_nmse"] = _finite(row.get("test_nmse"), f"{path}/{task_id}/test")
        result[task_id] = parsed
    if result.keys() != expected:
        raise ValueError(f"{path}: missing reference tasks")
    return result


def _timings(path: Path, split: str, tasks: dict) -> dict:
    entries = _json(path)
    if not isinstance(entries, list):
        raise ValueError(f"{path}: expected a list")
    expected = {task_id for task_id, task in tasks.items() if task["split"] == split}
    result = {}
    for row in entries:
        task_id = row.get("task_id")
        if task_id not in expected or task_id in result:
            raise ValueError(f"{path}: unknown or duplicated task {task_id!r}")
        values = {key: _finite(row.get(key), f"{path}/{task_id}/{key}") for key in TIMINGS}
        if values["total_seconds"] + 1e-9 < max(values[key] for key in TIMINGS[:-1]):
            raise ValueError(f"{path}: a component exceeds total time for {task_id}")
        result[task_id] = values
    if result.keys() != expected:
        raise ValueError(f"{path}: missing timing tasks")
    return {
        "task_count": len(result),
        "aggregate_seconds": {key: float(sum(row[key] for row in result.values())) for key in TIMINGS},
        "per_task_median_seconds": {
            key: float(np.median([row[key] for row in result.values()])) for key in TIMINGS
        },
        "interpretation": "All recipe-by-seed fits are batched; these are not method-specific runtimes.",
    }


def _validate_selector(selector: dict, development: dict, tasks: dict, config: dict) -> None:
    recipes, seeds = config["recipes"], config["initialization_seeds"]
    if selector.get("recipes") != recipes:
        raise ValueError("selector recipe order does not match config")
    task_ids = [task_id for task_id, task in tasks.items() if task["split"] == "development"]
    errors = np.array([
        [[development[(task_id, recipe, seed)]["validation_nmse"] for seed in seeds]
         for recipe in recipes] for task_id in task_ids
    ])
    score = np.log(np.median(errors, axis=2) + config["error_floor"]).mean(axis=0)
    expected_global = recipes[int(np.argmin(score))]
    unconditional = [i for i, recipe in enumerate(recipes) if not recipe.endswith("_spectral")]
    if not unconditional:
        raise ValueError("no unconditional recipe is available")
    expected_unconditional = recipes[min(unconditional, key=lambda i: score[i])]
    if selector.get("global_recipe") != expected_global:
        raise ValueError("global_recipe is inconsistent with development-only selection")
    if selector.get("global_unconditional_recipe") != expected_unconditional:
        raise ValueError("global_unconditional_recipe is inconsistent with development-only selection")


def _choices(choices: Any, holdout: dict, tasks: dict, selector: dict, config: dict) -> dict:
    expected = {task_id for task_id, task in tasks.items() if task["split"] == "holdout"}
    if not isinstance(choices, dict) or choices.keys() != expected:
        raise ValueError("holdout/choices.json must have exactly one entry for every holdout task")
    seeds, recipes = config["initialization_seeds"], config["recipes"]
    for task_id, row in choices.items():
        for key in ("feature_selected", "global", "global_unconditional"):
            if row.get(key) not in recipes:
                raise ValueError(f"{task_id}: unknown recipe for {key}")
        if row["global"] != selector["global_recipe"]:
            raise ValueError(f"{task_id}: global choice differs from the frozen selector")
        if row["global_unconditional"] != selector["global_unconditional_recipe"]:
            raise ValueError(f"{task_id}: unconditional global choice differs from the frozen selector")
        selected = row.get("validation_search_by_seed")
        if not isinstance(selected, dict) or selected.keys() != {str(seed) for seed in seeds}:
            raise ValueError(f"{task_id}: validation-search seed choices are incomplete")
        for seed in seeds:
            actual = selected[str(seed)]
            scores = [holdout[(task_id, recipe, seed)]["validation_nmse"] for recipe in recipes]
            expected_recipe = recipes[int(np.argmin(scores))]
            if actual != expected_recipe:
                raise ValueError(f"{task_id}/{seed}: validation search must use validation NMSE only")
    return choices


def stratified_comparison(candidate: np.ndarray, baseline: np.ndarray,
                          families: list[str], family_order: list[str], *,
                          error_floor: float, replicates: int, seed: int) -> dict:
    """Paired, equally weighted family means with within-family task resampling.

    Arrays contain one median-over-seeds error per function. Adding the fixed
    positive error floor matches the development-selection objective. Returning
    the transformed improvement distribution, rather than transforming its
    endpoints by hand, avoids reversing the interval for this decreasing map.
    """
    candidate = np.asarray(candidate, dtype=np.float64)
    baseline = np.asarray(baseline, dtype=np.float64)
    labels = np.asarray(families)
    if (candidate.ndim != 1 or baseline.shape != candidate.shape or labels.shape != candidate.shape
            or not candidate.size or not np.all(np.isfinite(candidate))
            or not np.all(np.isfinite(baseline)) or np.any(candidate < 0) or np.any(baseline < 0)):
        raise ValueError("comparison requires matched finite nonnegative per-function errors")
    if set(families) != set(family_order) or len(family_order) != len(set(family_order)):
        raise ValueError("comparison family labels and family order must match")
    _finite(error_floor, "error_floor", positive=True)
    _positive_integer(replicates, "bootstrap replicates")
    logs = np.log(candidate + error_floor) - np.log(baseline + error_floor)
    generator = np.random.default_rng(seed)
    draws = np.zeros(replicates, dtype=np.float64)
    family_means, counts = [], {}
    for family in family_order:
        group = logs[labels == family]
        if not group.size:
            raise ValueError(f"empty family: {family}")
        counts[family] = int(group.size)
        family_means.append(float(group.mean()))
        indices = generator.integers(group.size, size=(replicates, group.size))
        draws += group[indices].mean(axis=1) / len(family_order)
    mean_log_ratio = float(np.mean(family_means))
    improvement_draws = -np.expm1(draws)
    interval = np.quantile(improvement_draws, [0.025, 0.975])
    return {
        "relative_improvement": float(-np.expm1(mean_log_ratio)),
        "mean_log_ratio": mean_log_ratio,
        "ci95_low": float(interval[0]), "ci95_high": float(interval[1]),
        "bootstrap_replicates": replicates, "bootstrap_seed": seed,
        "bootstrap_unit": "function, resampled within family after seed aggregation",
        "family_weighting": "equal", "functions_per_family": counts,
        "error_floor_added": error_floor,
    }


def _function_rows(tasks: dict, holdout: dict, references: dict, choices: dict, config: dict) -> list[dict]:
    result, seeds = [], config["initialization_seeds"]
    for task_id, task in tasks.items():
        if task["split"] != "holdout":
            continue
        choice = choices[task_id]
        row = {"task_id": task_id, "family": task["family"]}
        for method in ("feature_selected", "global", "global_unconditional"):
            recipe = choice[method]
            row[method + "_recipe"] = recipe
            row[method + "_nmse"] = float(np.median([
                holdout[(task_id, recipe, seed)]["test_nmse"] for seed in seeds
            ]))
        row["validation_search_nmse"] = float(np.median([
            holdout[(task_id, choice["validation_search_by_seed"][str(seed)], seed)]["test_nmse"]
            for seed in seeds
        ]))
        row["validation_search_recipes_by_seed"] = json.dumps(
            choice["validation_search_by_seed"], sort_keys=True, ensure_ascii=False
        )
        row["interpolation_nmse"] = references[task_id]["test_nmse"]
        row["feature_vs_global_log_ratio"] = float(
            np.log(row["feature_selected_nmse"] + config["error_floor"])
            - np.log(row["global_nmse"] + config["error_floor"])
        )
        row["feature_vs_global_improvement"] = float(-np.expm1(row["feature_vs_global_log_ratio"]))
        result.append(row)
    return result


def _atlas_rows(tasks: dict, metrics: dict, config: dict) -> list[dict]:
    result = []
    seeds = config["initialization_seeds"]
    for split, phase_metrics in metrics.items():
        metric = "validation_nmse" if split == "development" else "test_nmse"
        for family in config["families"]:
            task_ids = [t for t, info in tasks.items() if info["split"] == split and info["family"] == family]
            for recipe in config["recipes"]:
                values = np.array([
                    np.median([phase_metrics[(task_id, recipe, seed)][metric] for seed in seeds])
                    for task_id in task_ids
                ])
                result.append({
                    "split": split, "family": family, "recipe": recipe, "metric": metric,
                    "n_functions": len(task_ids), "n_seeds_per_function": len(seeds),
                    "median_nmse": float(np.median(values)),
                    "q25_nmse": float(np.quantile(values, 0.25)),
                    "q75_nmse": float(np.quantile(values, 0.75)),
                    "min_nmse": float(values.min()), "max_nmse": float(values.max()),
                })
    return result


def _figure(path: Path, atlas: list[dict], config: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    lookup = {(row["family"], row["recipe"]): row["median_nmse"]
              for row in atlas if row["split"] == "holdout"}
    matrix = np.array([[lookup[(family, recipe)] for recipe in config["recipes"]]
                       for family in config["families"]])
    logged = np.log10(matrix + config["error_floor"])
    figure, axes = plt.subplots(figsize=(max(8, len(config["recipes"]) * 1.35),
                                        max(3.8, len(config["families"]) * 0.7 + 1.6)))
    plot = axes.imshow(logged, aspect="auto", cmap="viridis_r")
    axes.set_xticks(range(len(config["recipes"])), config["recipes"], rotation=35, ha="right")
    axes.set_yticks(range(len(config["families"])), config["families"])
    axes.set_title("Pilot atlas: held-out function error\nMedian over seeds, then median over functions")
    midpoint = float((logged.min() + logged.max()) / 2)
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            axes.text(column, row, f"{matrix[row, column]:.2g}", ha="center", va="center",
                      fontsize=9, color="white" if logged[row, column] > midpoint else "black")
    figure.colorbar(plot, ax=axes, label="log10 test NMSE (fixed numerical floor added)", shrink=0.85)
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    plt.close(figure)


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError("refusing to write an empty analysis table")
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _percentage(value: float) -> str:
    return f"{100 * value:+.2f}%"


def _report(summary: dict, config: dict, per_function: list[dict]) -> str:
    primary, cost = summary["primary"], summary["cost_accounting"]
    fixed = summary["frozen_selector"]["global_recipe"]
    seeds = len(config["initialization_seeds"])
    family_count = len(config["families"])
    threshold = 100 * config["practical_improvement"]
    lines = [
        f"# {summary['experiment_id']}：関数に応じた初期化選択のパイロット結果",
        "",
        "## 1. 一次比較の結果", "",
        f"**判定: {primary['decision']}（小規模パイロット）。** "
        f"観測特徴による選択を、開発関数で選ばれた固定レシピ `{fixed}` と比較した。"
        f"相対改善率は **{_percentage(primary['relative_improvement'])}**、"
        f"95%区間は **[{_percentage(primary['ci95_low'])}, {_percentage(primary['ci95_high'])}]**。",
        "",
        f"実用上の改善幅は事前設定の {threshold:g}%。区間の下端がこの幅を上回ればPASS、"
        "上端がこの幅を下回ればFAIL、それ以外はUNCERTAINとする。"
        "FAILはこの条件で設定した改善幅に達しないという判定であり、方法一般の不可能性を証明しない。",
        "",
        "一次比較はこの1件だけである。固定レシピの選択にはspectralレシピを含む全候補を使う。"
        "固定とはレシピ名を固定する意味で、spectralレシピ自体は各対象の訓練観測を使う。",
        "",
        "## 2. 評価条件と集計", "",
        "| 項目 | 実際の設定 |", "| --- | --- |",
        f"| 関数群 | {', '.join(config['families'])} |",
        f"| 開発 / 未使用評価関数 | {cost['development_functions']} / {cost['holdout_functions']} |",
        f"| 1群あたりの開発 / 評価関数 | {config['development_per_family']} / {config['holdout_per_family']} |",
        f"| 候補数 / 各関数の初期化シード数 | {len(config['recipes'])} / {seeds} |",
        f"| 隠れ幅 / 各ニューラルモデルの学習パラメータ数 | {config['width']} / {3 * config['width'] + 1} |",
        f"| 各モデルの更新回数 / 訓練バッチ | {config['steps']} / 全{config['n_train']}点 |",
        f"| 訓練 / 検証 / 評価の観測点数 | {config['n_train']} / {config['n_validation']} / {config['n_test']} |",
        f"| 初期化シード | {', '.join(map(str, config['initialization_seeds']))} |",
        f"| ブートストラップ反復 / 乱数シード | {config['bootstrap_replicates']} / {config['bootstrap_seed']} |",
    ]
    environment = summary["execution_environments"].get("holdout", {})
    if environment:
        cpu = environment.get("cpu", {})
        lines.extend([
            f"| 実行デバイス / CPU | {environment.get('device', '未記録')} / {cpu.get('model name', '未記録')} |",
            f"| 記録時CPU周波数 | {cpu.get('cpu MHz', '未記録')} MHz（固定クロックではない） |",
            f"| 数値型 / NumPy | {environment.get('dtype', '未記録')} / {environment.get('numpy', '未記録')} |",
            f"| スレッド設定 | `{json.dumps(environment.get('thread_settings', {}), ensure_ascii=False, sort_keys=True)}` |",
        ])
    else:
        lines.append("| 実行環境 | 保存済み環境記録なし。機種・クロックに関する効率比較はできない |")
    lines.extend([
        "",
        f"各関数・各方式の最終評価NMSEを{seeds}シードの中央値で集計した。"
        f"2方式の誤差に固定値 {config['error_floor']:g} を加え、その比の自然対数を関数ごとに計算した。"
        f"各群内で平均し、{family_count}群を等重みで平均した値を、比の幾何平均からの相対改善率へ変換した。"
        "正の値が誤差の減少、負の値が増加を示す。",
        "",
        "95%区間は各群内で関数を復元抽出する層別ブートストラップの百分位区間。"
        "初期化シードは関数内の反復であり、独立した関数の数に含めない。"
        "開発関数の選び直しや選択器の再学習に由来する変動は、この区間には含まれない。",
        "",
        "NMSEは訓練観測から求めた平均・標準偏差で目標値を正規化した後の平均二乗誤差。"
        "入力・出力とも無次元であり、この誤差と改善率も無次元。実時間の単位は秒。",
        "",
        "## 3. 方式ごとの実測値", "",
        "以下は各関数内のシード中央値を集めた分布で、一次比較の対数比集計とは別の記述統計。", "",
        "| 方式 | 評価NMSEの中央値 | 関数間の25–75百分位 |", "| --- | ---: | ---: |",
    ])
    for method in METHODS:
        values = np.array([row[method + "_nmse"] for row in per_function])
        lo, hi = np.quantile(values, [0.25, 0.75])
        lines.append(f"| {LABELS[method]} | {np.median(values):.6g} | {lo:.6g} – {hi:.6g} |")
    reference = np.array([row["interpolation_nmse"] for row in per_function])
    low, high = np.quantile(reference, [0.25, 0.75])
    lines.extend([
        "", "### 非ニューラルの参考比較", "",
        f"同じ{config['n_train']}個の訓練ラベルを使った区分線形補間の評価NMSE中央値は "
        f"**{np.median(reference):.6g}**、関数間25–75百分位は {low:.6g} – {high:.6g}。"
        "補間表の記憶容量とニューラルモデルのパラメータ数は一致しない。"
        "この参考比較を除外してニューラル方式の有用性を主張しない。",
        "", "### 探索的な追加比較", "",
        "以下の区間は多重比較補正をしていない。合否判定や追加の一次仮説には使用しない。", "",
        "| 比較（候補 / 基準） | 相対改善率 | 95%区間 |", "| --- | ---: | ---: |",
    ])
    for comparison in summary["exploratory"]:
        lines.append(f"| {LABELS[comparison['candidate']]} / {LABELS[comparison['baseline']]} | "
                     f"{_percentage(comparison['relative_improvement'])} | "
                     f"{_percentage(comparison['ci95_low'])} – {_percentage(comparison['ci95_high'])} |")
    lines.extend([
        "", "## 4. 計算費用", "",
        f"実験で実行したニューラル適合は、開発 {cost['development_neural_fits']} 件、"
        f"評価 {cost['holdout_neural_fits']} 件、合計 {cost['total_neural_fits']} 件。"
        f"設定上の総更新数は {cost['scheduled_optimizer_updates']}。"
        "全候補を評価するための費用と、選択器を新しい関数に適用する際の費用は区別する。",
        "",
        f"1つの新しい関数・1シードに適用する場合、観測特徴による選択と固定レシピは "
        f"ニューラル適合1件、検証データ探索は{len(config['recipes'])}件に相当する。"
        f"{seeds}シードの反復は評価のためであり、通常の適用に必須の費用として数えない。"
        "特徴抽出・選択・補間構築の費用は別に生じる。",
        "",
        "| 段階 | バッチ学習の合計秒 | 特徴計算の合計秒 | 評価・保存処理の合計秒 | タスク全体の合計秒 |",
        "| --- | ---: | ---: | ---: | ---: |",
    ])
    for phase in ("development", "holdout"):
        timing = cost["timings"][phase]["aggregate_seconds"]
        lines.append(f"| {phase} | {timing['training_seconds']:.3f} | {timing['descriptor_seconds']:.3f} | "
                     f"{timing['evaluation_seconds']:.3f} | {timing['total_seconds']:.3f} |")
    lines.extend([
        "",
        "これらは全レシピ・全シードをまとめて処理したバッチの実測値であり、"
        "方式別の単独実行時間ではない。1適合対全候補という件数差から、実時間の同倍率高速化は主張しない。"
        "実行ハードウェア・ライブラリ・スレッド条件は保存された実験環境記録を参照する。"
        "固定クロックでの方式別ベンチマークは実施していない。",
        "", "## 5. 完全性の確認と限界", "",
        f"- 全{cost['total_neural_fits']}個の関数・レシピ・シードのセルを確認し、重複・欠損を許容していない。",
        "- 開発データの評価NMSE欄は空欄であることを確認した。固定レシピの選択と検証データ探索の選択は、保存された検証NMSEと照合した。",
        "- 有限で非負の誤差を必須とし、失敗ペナルティを含む行も集計した。非有限値や不完全な記録は解析を停止する。",
        f"- 保存されたstatus別件数: `{json.dumps(summary['data_validation']['status_counts'], ensure_ascii=False, sort_keys=True)}`。",
        "- 小規模で人工的な1次元・無雑音関数の実験である。高次元、ノイズ、未知の関数群、深いネットワークへの一般化は未検証。",
        "- 活性化・初期化・固定の最適化設定を組にした比較であり、各方式を個別に最適調整した比較ではない。",
        "- 関数間のブートストラップは固定済み選択器に条件づけられる。小標本、開発集合の選択、周波数推定の窓効果、有限幅、有限更新数が主要な不確かさである。",
        "- 統計区間以外の系統的誤差を数値化していないため、合成標準不確かさや包含係数を付けた測定不確かさとしては報告しない。",
        "- この結果だけで離散的なパラメータ元素の存在、不可分性、普遍的な最適性、または文献手法に対する優越を主張しない。",
        "", "## 6. 保存した結果", "",
        "- `summary.json`: 一次比較、探索的比較、条件、件数、入力ファイルのハッシュ。",
        "- `per_function.csv`: 各評価関数の選択と、シードを集約した方式別誤差。",
        "- `atlas.csv`: 群・レシピごとの誤差分布。developmentは検証誤差、holdoutは評価誤差。",
        "- `atlas.png`: 未使用評価関数の群別・レシピ別誤差。各セルはシード中央値を関数間で再び中央値にした値。",
        "", "次に検証する問い: 開発関数を増やし選択器を固定したうえで、未知の関数への選択が、"
        "強い固定レシピと区分線形補間に対して、探索費用を含めても有利になるか。", "",
    ])
    return "\n".join(lines)


def analyze(input_directory: str | Path) -> dict:
    """Read saved outputs, validate them completely, and write five reports."""
    root = Path(input_directory).resolve()
    config = _json(root / "config.json")
    _validate_config(config)
    tasks = _manifest(config, _json(root / "manifest.json"))
    selector = _json(root / "selector.json")
    metrics, references, timings, environments = {}, {}, {}, {}
    source_paths = [root / name for name in ("config.json", "manifest.json", "selector.json")]
    for phase in ("development", "holdout"):
        phase_path = root / phase
        metrics[phase] = _metrics(phase_path / "metrics.csv", phase, tasks, config)
        references[phase] = _references(phase_path / "reference_metrics.csv", phase, tasks)
        timings[phase] = _timings(phase_path / "task_timings.json", phase, tasks)
        source_paths.extend(phase_path / name for name in
                            ("metrics.csv", "reference_metrics.csv", "task_timings.json"))
        environment_path = phase_path / "environment.json"
        if environment_path.exists():
            stored_environment = _json(environment_path)
            environments[phase] = {
                key: stored_environment[key] for key in
                ("device", "cpu", "dtype", "numpy", "python", "thread_settings", "timing_note")
                if key in stored_environment
            }
            source_paths.append(environment_path)
    _validate_selector(selector, metrics["development"], tasks, config)
    choice_path = root / "holdout" / "choices.json"
    choices = _choices(_json(choice_path), metrics["holdout"], tasks, selector, config)
    source_paths.append(choice_path)
    per_function = _function_rows(tasks, metrics["holdout"], references["holdout"], choices, config)
    family_labels = [row["family"] for row in per_function]

    def compare(candidate: str, baseline: str) -> dict:
        return {
            "candidate": candidate, "baseline": baseline,
            **stratified_comparison(
                np.array([row[candidate + "_nmse"] for row in per_function]),
                np.array([row[baseline + "_nmse"] for row in per_function]),
                family_labels, config["families"], error_floor=config["error_floor"],
                replicates=config["bootstrap_replicates"], seed=config["bootstrap_seed"],
            ),
        }

    primary = compare("feature_selected", "global")
    threshold = config["practical_improvement"]
    primary["practical_improvement_threshold"] = threshold
    primary["decision"] = ("PASS" if primary["ci95_low"] > threshold else
                           "FAIL" if primary["ci95_high"] < threshold else "UNCERTAIN")
    primary["scope"] = "single primary comparison; small synthetic pilot"
    exploratory = [compare(candidate, baseline) for candidate, baseline in (
        ("feature_selected", "global_unconditional"), ("validation_search", "global"),
        ("feature_selected", "validation_search"), ("feature_selected", "interpolation"),
        ("global", "interpolation"),
    )]
    for comparison in exploratory:
        comparison["scope"] = "exploratory; interval not adjusted for multiple comparisons; no PASS/FAIL"
    n_dev = sum(task["split"] == "development" for task in tasks.values())
    n_holdout = len(per_function)
    n_recipes, n_seeds = len(config["recipes"]), len(config["initialization_seeds"])
    total_fits = (n_dev + n_holdout) * n_recipes * n_seeds
    status_counts = {
        phase: dict(sorted(Counter(row["status"] for row in indexed.values()).items()))
        for phase, indexed in metrics.items()
    }
    summary = {
        "analysis_version": "1", "experiment_id": config.get("experiment_id", root.name),
        "config": config, "primary": primary, "exploratory": exploratory,
        "execution_environments": environments,
        "frozen_selector": {key: selector[key] for key in ("global_recipe", "global_unconditional_recipe")},
        "selection_counts": dict(sorted(Counter(row["feature_selected"] for row in choices.values()).items())),
        "data_validation": {
            "complete_unique_neural_cells": total_fits, "all_required_metrics_finite": True,
            "development_test_metrics_blank": True, "failure_rows_kept": True,
            "status_counts": status_counts,
            "global_and_validation_search_choices_rechecked": True,
        },
        "cost_accounting": {
            "development_functions": n_dev, "holdout_functions": n_holdout,
            "development_neural_fits": n_dev * n_recipes * n_seeds,
            "holdout_neural_fits": n_holdout * n_recipes * n_seeds,
            "total_neural_fits": total_fits,
            "scheduled_optimizer_updates": total_fits * config["steps"],
            "deployment_neural_fits_per_function_per_seed": {
                "feature_selected": 1, "global": 1, "global_unconditional": 1,
                "validation_search": n_recipes,
            },
            "seeds_are_evaluation_repetitions": True, "timings": timings,
            "method_specific_wall_time_efficiency_established": False,
            "nonneural_reference_is_parameter_matched": False,
        },
        "source_inputs_sha256": {
            str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in source_paths
        },
        "analysis_source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "limitations": [
            "Synthetic one-dimensional noiseless functions; limited functions per family.",
            "Uncertainty is conditional on one frozen development-fitted selector.",
            "Initialization seeds are aggregated, not treated as independent functions.",
            "Spectral recipes use target training observations even when the recipe name is fixed.",
            "One fixed optimization setting; not an independently tuned optimum for each method.",
            "Batched runtime does not identify single-method deployment latency.",
            "No claim of irreducible discrete elements, universality, or priority.",
        ],
    }
    atlas = _atlas_rows(tasks, metrics, config)
    with tempfile.TemporaryDirectory(prefix=".analysis-", dir=root) as temporary:
        stage = Path(temporary)
        (stage / "summary.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
        )
        _write_csv(stage / "per_function.csv", per_function)
        _write_csv(stage / "atlas.csv", atlas)
        (stage / "report_ja.md").write_text(_report(summary, config, per_function), encoding="utf-8")
        _figure(stage / "atlas.png", atlas, config)
        for name in ("summary.json", "per_function.csv", "atlas.csv", "report_ja.md", "atlas.png"):
            (stage / name).replace(root / name)
    return summary


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path, help="completed experiment output directory")
    args = parser.parse_args(argv)
    try:
        summary = analyze(args.input)
    except (ValueError, KeyError, OSError, TypeError) as exc:
        parser.error(str(exc))
    primary = summary["primary"]
    print(json.dumps({"experiment_id": summary["experiment_id"], "decision": primary["decision"],
                      "relative_improvement": primary["relative_improvement"],
                      "ci95": [primary["ci95_low"], primary["ci95_high"]]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
