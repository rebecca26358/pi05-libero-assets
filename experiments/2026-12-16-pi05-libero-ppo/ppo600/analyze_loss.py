"""Read-only PPO ledger analysis; CPU/Agg only, no training imports."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
from statistics import fmean, median

PRIMARY = (
    "actor/policy_loss", "critic/value_loss", "actor/total_loss",
    "critic/explained_variance", "actor/grad_norm",
    "actor/importance_sampling_clip_fraction", "actor/lr", "critic/lr",
)
SCALED = "96*actor/total_loss"
PLOT_KEYS = tuple(SCALED if key == "actor/total_loss" else key for key in PRIMARY)


def _finite(value, context: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{context}: expected numeric metric, got {value!r}")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{context}: non-finite value")
    return number


def _load(run: Path, start: int) -> tuple[list[dict], dict]:
    path = run / "updates.jsonl"
    digest = hashlib.sha256()
    rows = []
    with path.open("rb") as stream:
        for line_number, raw in enumerate(stream, 1):
            digest.update(raw)
            try:
                record = json.loads(raw)
            except (ValueError, UnicodeError) as exc:
                raise ValueError(f"{path}:{line_number}: invalid/incomplete JSON") from exc
            step = record.get("completed_update") if isinstance(record, dict) else None
            expected = start + len(rows)
            if type(step) is not int or step != expected:
                raise ValueError(f"{path}:{line_number}: expected completed_update={expected}, got {step!r}")
            if "sampling_weight_step" in record and (
                type(record["sampling_weight_step"]) is not int
                or record["sampling_weight_step"] != step - 1
            ):
                raise ValueError(f"{path}:{line_number}: wrong sampling weight version")
            ranks = record.get("training_metrics")
            if not isinstance(ranks, list) or len(ranks) != 4 or not all(isinstance(m, dict) for m in ranks):
                raise ValueError(f"{path}:{line_number}: expected four allreduced metric dictionaries")
            keys = set(ranks[0])
            if not set(PRIMARY) <= keys or any(set(m) != keys for m in ranks):
                raise ValueError(f"{path}:{line_number}: missing/inconsistent metric keys")
            metrics = {key: _finite(value, f"{path}:{line_number}:{key}") for key, value in ranks[0].items()}
            for rank, other in enumerate(ranks[1:], 1):
                for key in keys:
                    value = _finite(other[key], f"{path}:{line_number}:rank{rank}:{key}")
                    if value != metrics[key]:
                        raise ValueError(f"{path}:{line_number}: rank{rank} {key} differs; not one allreduced sample")
            metrics[SCALED] = _finite(96 * metrics["actor/total_loss"], f"step{step}:scaled loss")
            rows.append({"completed_update": step, "metrics": metrics})
    return rows, {"path": str(path), "sha256": digest.hexdigest(), "updates": len(rows)}


def _window(rows: list[dict], requested: int) -> dict:
    selected = rows[-requested:]
    if not selected:
        return {"requested": requested, "count": 0,
                "start_update": None, "end_update": None, "metrics": {}}
    keys = sorted(set.intersection(*(set(row["metrics"]) for row in selected)))
    metrics = {}
    for key in keys:
        values = [row["metrics"][key] for row in selected]
        metrics[key] = {"mean": fmean(values), "median": median(values), "min": min(values),
                        "max": max(values), "first": values[0], "last": values[-1]}
    return {"requested": requested, "count": len(selected),
            "start_update": selected[0]["completed_update"],
            "end_update": selected[-1]["completed_update"], "metrics": metrics}


def _rolling(rows: list[dict], restart: bool) -> list[dict]:
    output = []
    segment_start = 0
    for index, row in enumerate(rows):
        if restart and row["completed_update"] == 501:
            segment_start = index
        selected = rows[max(segment_start, index - 24):index + 1]
        output.append({"count": len(selected), **{
            key: fmean(item["metrics"][key] for item in selected) for key in PLOT_KEYS
        }})
    return output


def refresh_loss_outputs(source_run: Path | str, continuation_run: Path | str | None,
                         output_dir: Path | str) -> dict:
    """Refresh owned CSV, PNG and JSON from source 1..500 and optional 501..N.

    Every persisted row is one update, not four rank samples. Reject malformed,
    discontinuous, unequal-rank or non-finite metrics before writing. Trend
    warnings are descriptive only and never change hyperparameters or stop PPO.
    Sliding means use up to 25 available rows and reset at the process boundary.
    Latest windows and trends use only the continuation segment when supplied.
    Output inside a continuation run must be its independent loss_assets directory.
    """
    source = Path(source_run).resolve()
    continuation = Path(continuation_run).resolve() if continuation_run is not None else None
    out = Path(output_dir).resolve()
    if continuation == source:
        raise ValueError("continuation_run must differ from source_run")
    if out == source or source in out.parents or out in source.parents:
        raise ValueError("output_dir must be outside source_run and its ancestors")
    if continuation is not None and (
        out == continuation or out in continuation.parents
        or (continuation in out.parents and out != continuation / "loss_assets")
    ):
        raise ValueError("output_dir inside continuation_run must be its independent loss_assets subdirectory")
    for run in (source, continuation):
        if run is not None:
            ledger = (run / "updates.jsonl").resolve()
            if out == ledger or ledger in out.parents or out in ledger.parents:
                raise ValueError("output_dir must not overlap an input ledger path")
    for name in ("loss.csv", "loss.png", "loss_summary.json", ".mplconfig"):
        if out not in (out / name).resolve().parents:
            raise ValueError("loss_assets outputs must not escape output_dir via symlinks")
    rows, source_info = _load(source, 1)
    if len(rows) != 500:
        raise ValueError(f"source must contain exactly updates 1..500, got {len(rows)}")
    inputs = [source_info]
    warnings = [
        "One allreduced sample per update; ranks are not independent observations.",
        "KL/classic clip at the pre-update position do not establish absence of policy drift.",
        "Finite losses need not decrease monotonically; trend warnings do not tune or stop training.",
    ]
    window_rows = rows
    if continuation is not None:
        extra, info = _load(continuation, 501)
        inputs.append(info)
        rows.extend(extra)
        window_rows = extra
        if not extra:
            warnings.append("Continuation ledger is empty; no new updates; only source updates are available for curves/CSV.")
    common_keys = set.intersection(*(set(row["metrics"]) for row in rows))
    if any(set(row["metrics"]) != common_keys for row in rows):
        warnings.append("Optional metric keys vary; each summary window/CSV uses its own intersection.")
    residuals = [row["metrics"][SCALED] - (
        row["metrics"]["actor/policy_loss"] + row["metrics"]["critic/value_loss"]
    ) for row in rows]
    relation = {"max_abs_residual": max(abs(value) for value in residuals),
                "mean_abs_residual": fmean(abs(value) for value in residuals),
                "formula": "96*actor/total_loss ~= actor/policy_loss + critic/value_loss"}
    if relation["max_abs_residual"] > 1e-5:
        warnings.append("Loss scaling relation residual exceeds 1e-5; inspect the persisted loss convention.")
    last50 = _window(window_rows, 50)
    trends = {}
    if last50["count"] == 50:
        prior25, recent25 = _window(window_rows[-50:-25], 25), _window(window_rows, 25)
        for key, direction in (("critic/value_loss", 1), ("actor/grad_norm", 1),
                               ("critic/explained_variance", -1),
                               ("actor/importance_sampling_clip_fraction", 1)):
            before, after = prior25["metrics"][key]["mean"], recent25["metrics"][key]["mean"]
            delta = after - before
            trends[key] = {"previous_25_mean": before, "recent_25_mean": after, "delta": delta}
            if direction * delta > 0:
                warnings.append(f"Trend only: {key} {'rises' if direction == 1 else 'falls'} across the last two 25-update blocks ({before:.6g} -> {after:.6g}); not statistical significance.")
    else:
        warnings.append(f"last_50_trends unavailable: only {last50['count']} continuation updates; require two complete 25-update blocks (50 updates) from the same segment. Latest windows report available counts only.")
    restart = continuation is not None
    rolling = _rolling(rows, restart)
    summary = {"completed_update": rows[-1]["completed_update"], "update_count": len(rows),
               "rank_samples_per_update": 1, "inputs": inputs,
               "restart_boundary": 500 if restart else None,
               "rolling_window": 25, "rolling_last_count": rolling[-1]["count"],
               "all": _window(rows, len(rows)), "last_10": _window(window_rows, 10),
               "last_50": last50, "scaling_relation": relation,
               "last_50_trends": trends, "warnings": warnings,
               "ten_step_overviews": [_window(rows[:index], 10) for index in range(10, len(rows) + 1, 10)],
               "outputs": {"csv": str(out / "loss.csv"), "plot": str(out / "loss.png"),
                           "summary": str(out / "loss_summary.json")}}
    # Reject derived overflow too; JSON output is strictly finite.
    json.dumps(summary, allow_nan=False)
    for value in rolling:
        for key in PLOT_KEYS:
            _finite(value[key], f"rolling:{key}")
    out.mkdir(parents=True, exist_ok=True)
    os.environ["MPLCONFIGDIR"] = str(out / ".mplconfig")
    import matplotlib
    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    keys = sorted(common_keys)
    with (out / "loss.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["completed_update", *keys, "rolling_samples", *(f"ma25:{key}" for key in PLOT_KEYS)])
        for row, smooth in zip(rows, rolling):
            writer.writerow([row["completed_update"], *(row["metrics"][key] for key in keys),
                             smooth["count"], *(smooth[key] for key in PLOT_KEYS)])
    figure, axes = plt.subplots(4, 2, figsize=(14, 15), constrained_layout=True)
    steps = [row["completed_update"] for row in rows]
    for axis, key in zip(axes.flat, PLOT_KEYS):
        axis.plot(steps, [row["metrics"][key] for row in rows], alpha=0.30, linewidth=0.7, label="raw: one sample/update")
        # Separate lines at restart; do not visually bridge different processes.
        segments = ((0, 500), (500, len(rows))) if restart else ((0, len(rows)),)
        for lo, hi in segments:
            if hi > lo:
                axis.plot(steps[lo:hi], [value[key] for value in rolling[lo:hi]],
                          color="tab:orange", linewidth=1.6,
                          label="trailing mean: min(25, available)" if lo == 0 else None)
        if restart:
            axis.axvline(500, color="tab:red", linestyle="--", linewidth=1, label="restart boundary: 500")
        axis.set_title(key + (" (pre-clipping)" if key == "actor/grad_norm" else ""))
        axis.set_xlabel("Completed PPO update")
        axis.grid(alpha=0.2)
        axis.legend(fontsize=7)
        axis.ticklabel_format(axis="y", style="sci", scilimits=(-3, 3), useOffset=False)
    figure.suptitle(f"Persisted PPO losses: 1..{steps[-1]} | no training executed", fontsize=15)
    try:
        figure.savefig(out / "loss.png", dpi=150)
    finally:
        plt.close(figure)
    (out / "loss_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-run", required=True, type=Path)
    parser.add_argument("--continuation-run", type=Path, default=None)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    result = refresh_loss_outputs(args.source_run, args.continuation_run, args.output_dir)
    print(json.dumps({key: result[key] for key in ("completed_update", "last_10", "last_50", "warnings", "outputs")}, ensure_ascii=False, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
