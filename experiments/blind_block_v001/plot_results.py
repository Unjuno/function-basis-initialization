#!/usr/bin/env python3
"""Render descriptive figures only from completed blind-block-v001 records.

This reporting utility does not import or run teacher, fitter, or model code.
It verifies the hashes of consumed scientific records, compares plotted counts
with summary.json, and writes into a new output directory without overwriting.
Reporting dependencies: Matplotlib (prepared with 3.10.8), NumPy, and the
Noto Sans CJK JP font. Matplotlib is separate from the frozen experiment stack.

Example:
    python -B plot_results.py --results PATH/TO/RESULTS --out NEW_FIGURE_DIRECTORY
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import gzip
import hashlib
import json
from pathlib import Path
import platform

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np


POLICIES = ("warm_fit", "cold_fit", "scrambled_fit", "warm_fixed", "cold_fixed", "scrambled_fixed")
FAMILY_POLICIES = ("warm_fit", "cold_fit", "scrambled_fit", "warm_fixed")
LABELS = {
    "warm_fit": "warm / 全係数適合",
    "cold_fit": "cold / 全係数適合",
    "scrambled_fit": "scrambled / 全係数適合",
    "warm_fixed": "warm / 内部固定",
    "cold_fixed": "cold / 内部固定",
    "scrambled_fixed": "scrambled / 内部固定",
}
COLORS = {
    "warm_fit": "#18776b", "cold_fit": "#5371a2", "scrambled_fit": "#c87a33",
    "warm_fixed": "#69a99f", "cold_fixed": "#9badca", "scrambled_fixed": "#deb28a",
}
BLUE, ORANGE, INK, GREY, RED = "#5371a2", "#c87a33", "#17243b", "#64748b", "#a33d3d"
INTEGER_FIELDS = {
    "slots", "scalar_count", "coefficient_bytes", "json_bytes", "teacher_scalar_count", "teacher_json_bytes",
    "compressed", "local_pass", "full_pass", "success", "outer_success", "head_unchanged",
}
TEXT_FIELDS = {"id", "split", "family", "policy"}


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read_json(path):
    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as handle:
        return json.load(handle)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def font_style():
    font = font_manager.findfont(font_manager.FontProperties(family="Noto Sans CJK JP"), fallback_to_default=False)
    plt.rcParams.update({
        "font.family": "Noto Sans CJK JP", "font.size": 10,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.titleweight": "bold", "axes.labelcolor": "#334155",
        "text.color": INK, "axes.edgecolor": "#cbd5e1",
        "axes.unicode_minus": False, "savefig.facecolor": "white",
        "pdf.fonttype": 42, "ps.fonttype": 42,
    })
    return font


def load_results(results):
    """Read and validate completed records; no numerical experiment is run."""
    results = Path(results)
    required = ("results_seal.json", "summary.json", "metrics.csv", "config.json", "deployments.json.gz", "fit_seal.json")
    missing = [name for name in required if not (results / name).is_file()]
    require(not missing, "Completed scientific records are required; missing: " + ", ".join(missing))
    seal = read_json(results / "results_seal.json")
    hashes = {"results_seal.json": file_hash(results / "results_seal.json")}

    def checked(name):
        actual = file_hash(results / name)
        require(seal["files"].get(name) == actual, "Result-seal hash mismatch: " + name)
        hashes[name] = actual
        return results / name

    q, summary = read_json(checked("config.json")), read_json(checked("summary.json"))
    require(q["experiment"] == summary["experiment"] == "blind-block-v001", "Unexpected experiment")
    require(summary["fit_seal_sha256"] == file_hash(checked("fit_seal.json")), "Fit-seal identity mismatch")
    with checked("metrics.csv").open(newline="", encoding="utf-8") as handle:
        rows = []
        for raw in csv.DictReader(handle):
            row = {key: value if key in TEXT_FIELDS else int(value) if key in INTEGER_FIELDS else float(value)
                   for key, value in raw.items()}
            require(all(np.isfinite(value) for key, value in row.items() if key not in TEXT_FIELDS), "Nonfinite metric")
            require(row["success"] in (0, 1), "Invalid success indicator")
            rows.append(row)
    require(len(rows) == summary["selected_prediction_rows"], "Incomplete metric rows")
    require(len({(row["id"], row["policy"]) for row in rows}) == len(rows), "Duplicate teacher/policy rows")
    confirmation = [row for row in rows if row["split"] == "confirmation"]
    families = q["confirmation"]["families"]
    expected_n = len(families) * q["confirmation"]["per_family"]
    counts = {}
    ids = None
    for policy in POLICIES:
        rr = [row for row in confirmation if row["policy"] == policy]
        require(len(rr) == expected_n, "Wrong confirmation denominator: " + policy)
        current_ids = [row["id"] for row in rr]
        require(ids is None or current_ids == ids, "Policies do not share the same teacher order")
        ids = current_ids
        k = sum(row["success"] for row in rr)
        require(k == summary["policies"]["confirmation"][policy]["successes"], "Summary/CSV success mismatch")
        require(len(rr) == summary["policies"]["confirmation"][policy]["n"], "Summary/CSV denominator mismatch")
        for family in families:
            family_rows = [row for row in rr if row["family"] == family]
            require(len(family_rows) == q["confirmation"]["per_family"], "Wrong family denominator")
            expected = summary["families"][family][policy]
            require(expected["n"] == len(family_rows) and expected["successes"] == sum(r["success"] for r in family_rows),
                    "Summary/CSV family count mismatch")
        counts[policy] = {"n": len(rr), "successes": k, "failures": len(rr) - k}
    require(summary["primary"]["policy"] == q["primary"]["policy"] == "warm_fit", "Unexpected primary policy")
    require(summary["primary"]["successes"] == counts["warm_fit"]["successes"] and
            summary["primary"]["n"] == expected_n, "Primary count mismatch")
    teacher_counts = {row["teacher_scalar_count"] for row in confirmation}
    require(teacher_counts == {57}, "This report expects the frozen 57-scalar teacher")
    require(all(row["head_unchanged"] == 1 for row in confirmation), "A downstream head changed")
    deployments = read_json(checked("deployments.json.gz"))
    dep_by_id = {row["id"]: row for row in deployments}
    require(len(dep_by_id) == len(deployments), "Duplicate deployment teacher")
    return dict(results=results, config=q, summary=summary, rows=rows, confirmation=confirmation,
                families=families, n=expected_n, counts=counts, deployments=dep_by_id,
                checked=checked, input_hashes=hashes)


def load_examples(data):
    """Prespecified reporting rule: first success and first failure in CSV order."""
    ordered = [r for r in data["confirmation"] if r["policy"] == "warm_fit"]
    examples = []
    for outcome in (1, 0):
        first = next(((index, row) for index, row in enumerate(ordered) if row["success"] == outcome), None)
        examples.append(None if first is None else {"index": first[0], "row": first[1], "outcome": outcome})
    wanted = {example["row"]["id"] for example in examples if example is not None}
    found = {}
    for path in sorted(data["results"].glob("predictions_*.npz")):
        if not wanted - set(found):
            break
        checked = data["checked"](path.name)
        with np.load(checked, allow_pickle=False) as archive:
            identities = [str(v) for v in archive["ids"]]
            for row_index, identity in enumerate(identities):
                if identity not in wanted:
                    continue
                require(identity not in found, "Duplicate example in prediction archives")
                fields = [f"x_{region}" for region in ("test", "outer")]
                fields += [f"{label}_{kind}_{region}" for region in ("test", "outer")
                           for kind in ("block", "full") for label in ("teacher", "warm_fit")]
                found[identity] = {field: np.asarray(archive[field][row_index], dtype=np.float64) for field in fields}
    require(set(found) == wanted, "An example is missing from saved predictions")
    for example in examples:
        if example is None:
            continue
        row, raw = example["row"], found[example["row"]["id"]]
        deployment = data["deployments"][row["id"]]
        errors = {}
        for kind, scale_key, metric in (("block", "local_sd", "local"), ("full", "full_sd", "full")):
            scale = deployment[scale_key]
            require(np.isfinite(scale) and scale > 0, "Invalid saved normalization")
            for region in ("test", "outer"):
                x = raw[f"x_{region}"]
                delta = (raw[f"warm_fit_{kind}_{region}"] - raw[f"teacher_{kind}_{region}"]) / scale
                require(x.ndim == 1 and x.shape == delta.shape and np.isfinite(delta).all(), "Invalid saved prediction shape")
                computed = (float(np.sqrt(np.mean(delta * delta))), float(np.max(np.abs(delta))))
                expected = (row[f"{metric}_{region}_rmse"], row[f"{metric}_{region}_max"])
                require(np.allclose(computed, expected, rtol=5e-11, atol=5e-12), "Saved prediction/CSV error mismatch")
                errors[f"{kind}_{region}"] = delta
        example.update(raw=raw, errors=errors, deployment=deployment)
    return examples


def grid_style(ax, axis="x"):
    ax.grid(axis=axis, alpha=.15)
    ax.set_axisbelow(True)


def save_figure(fig, out, stem):
    files = []
    for extension in ("png", "pdf"):
        target = out / f"{stem}.{extension}"
        require(not target.exists(), "Refusing to overwrite: " + str(target))
        fig.savefig(target, dpi=190 if extension == "png" else None)
        files.append(target)
    plt.close(fig)
    return files


def overview_figure(data, out):
    q, n, primary = data["config"], data["n"], data["summary"]["primary"]
    fig = plt.figure(figsize=(15, 10.1))
    gs = fig.add_gridspec(2, 2, left=.16, right=.96, top=.79, bottom=.17,
                          height_ratios=(1, 1.03), hspace=.48, wspace=.43)
    ax_rate, ax_family, ax_size = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, :])
    fig.suptitle(f"学習済み block の置換と小型化：同分布の確認 {n} 教師", x=.055, y=.965,
                 ha="left", fontsize=18, fontweight="bold")
    oq = q["observations"]
    fig.text(.055, .916,
             f"各教師で6政策を比較  |  {len(data['families'])}群を等重み  |  訓練{oq['n_train']}・検証{oq['n_val']}・内側評価{oq['n_test']}点  |  下流7係数は固定", fontsize=11)
    fig.text(.055, .874,
             f"一次 warm_fit：{primary['decision']}   {primary['successes']}/{n} 成功  "
             f"（保守的片側95% 下限 {100*primary['conservative_lower95']:.1f}%・上限 {100*primary['conservative_upper95']:.1f}%、判定境界50%）",
             fontsize=11, color=COLORS["warm_fit"])

    for index, policy in enumerate(POLICIES):
        count = data["counts"][policy]
        rate = 100. * count["successes"] / count["n"]
        ax_rate.barh(index, rate, color=COLORS[policy], height=.65)
        ax_rate.text(min(rate + 1.2, 100.), index, f"{count['successes']}/{n}  ({rate:.1f}%)",
                     va="center", ha="left", fontsize=9, color=INK)
    ax_rate.set(yticks=np.arange(6), yticklabels=[LABELS[p] for p in POLICIES],
                xlim=(0, 127), xlabel="合格率（%）", title="A  6政策の記述的な合格率")
    ax_rate.set_xticks([0, 25, 50, 75, 100])
    ax_rate.invert_yaxis()
    ax_rate.tick_params(axis="y", labelsize=9)
    grid_style(ax_rate)

    matrix = np.array([[data["summary"]["families"][family][policy]["successes"]
                        for policy in FAMILY_POLICIES] for family in data["families"]])
    family_n = q["confirmation"]["per_family"]
    ax_family.imshow(matrix / family_n, cmap="BuGn", vmin=0., vmax=1., aspect="auto")
    for i in range(len(data["families"])):
        for j in range(len(FAMILY_POLICIES)):
            ax_family.text(j, i, f"{matrix[i, j]}/{family_n}\n{100*matrix[i, j]/family_n:.1f}%",
                           ha="center", va="center", fontsize=9,
                           color="white" if matrix[i, j] / family_n > .6 else INK)
    ax_family.set(xticks=range(4), yticks=range(len(data["families"])), yticklabels=data["families"],
                  title=f"B  群別の成績（各{family_n}教師）")
    ax_family.set_xticklabels(["warm\n全係数", "cold\n全係数", "scrambled\n全係数", "warm\n内部固定"], fontsize=9)
    ax_family.tick_params(length=0, pad=7)
    for spine in ax_family.spines.values():
        spine.set_visible(False)

    teacher_count = 57
    boundary = teacher_count * q["thresholds"]["max_scalar_ratio"]
    ax_size.axvline(teacher_count, color=GREY, linestyle="--", linewidth=1.3)
    ax_size.axvline(boundary, color=RED, linestyle=":", linewidth=1.1)
    ax_size.text(teacher_count, -.8, "元教師 57", ha="center", color=GREY, fontsize=9)
    ax_size.text(boundary, -.8, f"50%境界 {boundary:g}", ha="center", color=RED, fontsize=9)
    for index, policy in enumerate(POLICIES):
        good = [r["scalar_count"] for r in data["confirmation"] if r["policy"] == policy and r["success"]]
        count = data["counts"][policy]
        if good:
            ax_size.hlines(index, min(good), max(good), color=COLORS[policy], linewidth=3)
            ax_size.plot(float(np.median(good)), index, "o", color=COLORS[policy], markersize=7)
            ax_size.text(32, index, f"中央値 {np.median(good):g}  [{min(good)}, {max(good)}]", va="center", fontsize=9)
        else:
            ax_size.text(10, index, "成功例なし", va="center", fontsize=9, color=GREY)
        ax_size.text(62, index, f"成功 {count['successes']} / 失敗 {count['failures']}", va="center", fontsize=9)
    ax_size.set(yticks=np.arange(6), yticklabels=[LABELS[p] for p in POLICIES], xlim=(0, 84),
                ylim=(5.65, -1.13), xlabel="配備全体の格納スカラー数（block＋固定下流）",
                title="C  成功例の格納量：点＝中央値、線＝最小–最大／失敗数も併記")
    ax_size.set_xticks([0, 9, 15, 21, 28.5, 57])
    ax_size.tick_params(axis="y", labelsize=9)
    grid_style(ax_size)
    fig.text(.055, .111,
             f"成功＝局所・下流とも検証{oq['n_val']}点と内側{oq['n_test']}点で RMSE≤{q['thresholds']['rmse']:g}、最大誤差≤{q['thresholds']['max_abs']:g}、かつ格納スカラー比・JSON byte比≤50%。", fontsize=9)
    fig.text(.055, .078,
             "「内部固定」も出力LSと初期bank選択を行う。Cは成功例に条件付けた記述。全政策は同じ教師を使う対応比較。", fontsize=9)
    fig.text(.055, .045,
             "有限評価点での結果であり、連続区間の保証や速度優越は示さない。未学習関数群（OOD）はこの図・一次母数に含めない。", fontsize=9)
    fig.text(.055, .018, "出典：保存された metrics.csv / summary.json。一次境界は4群の片側98.75%二項境界の等平均。", fontsize=8, color=GREY)
    return save_figure(fig, out, "blind_block_confirmation_overview")


def examples_figure(data, examples, out):
    q = data["config"]
    domain, outer = q["observations"]["domain"], q["observations"]["outer"]
    threshold = q["thresholds"]["max_abs"]
    fig, axes = plt.subplots(2, 2, figsize=(15, 9.6))
    fig.subplots_adjust(left=.085, right=.965, top=.79, bottom=.22, hspace=.62, wspace=.22)
    fig.suptitle("保存評価点で見る warm_fit の局所・下流誤差", x=.055, y=.965,
                 ha="left", fontsize=18, fontweight="bold")
    fig.text(.055, .916, "事後選定の例示：確認教師の保存順で最初の成功と最初の失敗。代表例や追加の独立標本とは扱わない。", fontsize=11)
    fig.text(.055, .872, "青＝内側評価点、橙＝域外評価点、赤破線＝最大誤差の閾値。教師との差を保存した訓練尺度で規格化。", fontsize=10)
    extent = max([threshold * 1.5] + [float(np.max(np.abs(value))) for example in examples if example is not None
                                    for value in example["errors"].values()]) * 1.15
    for row_index, example in enumerate(examples):
        outcome = "成功" if row_index == 0 else "失敗"
        if example is None:
            for ax in axes[row_index]:
                ax.axis("off")
                ax.text(.5, .5, f"該当する{outcome}例はありません", transform=ax.transAxes,
                        ha="center", va="center", fontsize=14, color=GREY)
            continue
        record = example["row"]
        for col, (kind, metric, title) in enumerate((("block", "local", "局所 block"), ("full", "full", "固定下流 full"))):
            ax = axes[row_index, col]
            ax.axvspan(-outer, -domain, color=ORANGE, alpha=.06)
            ax.axvspan(domain, outer, color=ORANGE, alpha=.06)
            ax.axhline(0., color=GREY, linewidth=.8)
            for sign in (-1, 1):
                ax.axhline(sign * threshold, color=RED, linestyle="--", linewidth=.8)
                ax.axvline(sign * domain, color=GREY, linestyle=":", linewidth=.8)
            for region, color in (("test", BLUE), ("outer", ORANGE)):
                x = example["raw"][f"x_{region}"]
                delta = example["errors"][f"{kind}_{region}"]
                subsets = [np.ones(len(x), dtype=bool)] if region == "test" else [x < -domain, x > domain]
                for use in subsets:
                    order = np.argsort(x[use])
                    ax.plot(x[use][order], delta[use][order], color=color, linewidth=.65,
                            marker=".", markersize=1.5)
            ax.set_yscale("symlog", linthresh=threshold, linscale=1.)
            ax.set(xlim=(-outer, outer), ylim=(-extent, extent), xlabel="入力 x（無次元）",
                   ylabel="(圧縮 − 教師) / 訓練尺度",
                   title=f"{outcome}例 #{example['index'] + 1}  {record['family']}  |  {title}")
            # Do not crowd +/-0.01 and zero inside the linear center of symlog.
            positive_ticks = [threshold] if extent < 10 * threshold else [
                10. ** exponent for exponent in range(int(np.ceil(np.log10(threshold))),
                                                      int(np.floor(np.log10(extent))) + 1)]
            ticks = [-value for value in reversed(positive_ticks)] + [0.] + positive_ticks
            ax.set_yticks(ticks, labels=[f"{value:g}" for value in ticks])
            ax.set_xticks([-outer, -domain, 0., domain, outer])
            ax.grid(axis="y", alpha=.13)
            text = (f"内側 RMSE {record[f'{metric}_test_rmse']:.3g} / 最大 {record[f'{metric}_test_max']:.3g}\n"
                    f"域外 RMSE {record[f'{metric}_outer_rmse']:.3g} / 最大 {record[f'{metric}_outer_max']:.3g}")
            ax.text(.02, .97, text, transform=ax.transAxes, va="top", fontsize=8,
                    bbox=dict(facecolor="white", edgecolor="none", alpha=.9, pad=2))
        causes = []
        if not record["local_pass"]:
            causes.append("局所の検証/内側精度")
        if not record["full_pass"]:
            causes.append("下流の検証/内側精度")
        if not record["compressed"]:
            causes.append("格納比")
        detail = "合格条件をすべて満たす" if record["success"] else "未達：" + "、".join(causes)
        pos = axes[row_index, 0].get_position()
        fig.text(.085, pos.y0 - .065,
                 f"{record['id']}  |  格納 {record['scalar_count']}/57 scalars・JSON比 {record['json_ratio']:.3f}  |  {detail}", fontsize=8, color=GREY)
    fig.text(.055, .10,
             f"同じ{data['n']}確認教師からの例示。各教師の内側{q['observations']['n_test']}点・域外{q['observations']['n_outer']}点を使用。域外は一次合否に含めない。", fontsize=9)
    fig.text(.055, .075,
             f"尺度は max(訓練std, {q['observations']['scale_floor']:g})。縦軸は全パネルで共通の symlog（±{threshold:g}以内は線形）。", fontsize=9)
    fig.text(.055, .05, "線は保存点をつなぐ表示で、連続区間の誤差保証ではない。下流7係数は固定。成功には検証精度と格納量も要求する。", fontsize=9)
    fig.text(.055, .025,
             "出典：predictions_*.npz / deployments.json.gz / metrics.csv。", fontsize=8, color=GREY)
    return save_figure(fig, out, "blind_block_saved_error_examples")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", required=True, type=Path, help="Completed sealed experiment result directory")
    parser.add_argument("--out", required=True, type=Path, help="New figure directory; must not already exist")
    args = parser.parse_args()
    results, out = args.results.resolve(), args.out.resolve()
    if out.exists():
        raise FileExistsError("Refusing to overwrite figure directory: " + str(out))
    data = load_results(results)
    examples = load_examples(data)
    font = font_style()
    out.mkdir(parents=True, exist_ok=False)
    outputs = overview_figure(data, out) + examples_figure(data, examples, out)
    report = {
        "schema": 1, "purpose": "Descriptive reporting of completed frozen records; no fitting or generation.",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "experiment": "blind-block-v001", "plot_script_sha256": file_hash(Path(__file__)),
        "input_hashes": data["input_hashes"], "confirmation_counts": data["counts"],
        "primary_as_saved": data["summary"]["primary"],
        "example_rule": "Post-outcome illustration: first warm_fit success and first failure in confirmation CSV order; not representative sampling.",
        "examples": [None if example is None else {"id": example["row"]["id"], "index_zero_based": example["index"],
                     "outcome": example["outcome"], "family": example["row"]["family"]} for example in examples],
        "scope": "Confirmation only; fixed downstream; finite-point fidelity; no continuous-domain, OOD, latency or temperature claim.",
        "runtime": {"python": platform.python_version(), "numpy": np.__version__, "matplotlib": matplotlib.__version__,
                    "font_family": "Noto Sans CJK JP", "font_file_sha256": file_hash(font)},
        "outputs": {path.name: file_hash(path) for path in outputs},
    }
    with (out / "figure_manifest.json").open("xb") as handle:
        handle.write(canonical(report) + b"\n")
    print(json.dumps({"status": "OK", "output_directory": str(out),
                      "figures": [path.name for path in outputs], "examples": report["examples"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
