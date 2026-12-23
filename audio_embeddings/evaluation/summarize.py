"""Cross-run summary graphs over every experiment run under a base directory.

``python -m audio_embeddings summarize --base-dir DIR`` discovers run
directories (``<dataset>-<backbone>-<sha256(config)[:12]>``), validates their
``run.json``, pools their score rows and draws one learning-curve figure per
(dataset, backbone, metric). Problems with individual runs become warnings in
``summary/report.md`` instead of crashing the command.
"""
from __future__ import annotations

import csv
import json
import math
import os
import re
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from ..data.registry import (LOWER_IS_BETTER, MULTI_LABEL_METRICS, SEGMENT_METRICS,
                             SINGLE_LABEL_METRICS, get_spec)
from ..paths import ensure_outside_repo
from ..io_utils import atomic_write_text
from .reporting import _aggregate, _write_csv

RUN_DIR_PATTERN = re.compile(r"^[a-z0-9_-]+-(ssast|beats)-[0-9a-f]{12}$")
REFERENCE_METHOD = "full_label_supervised_reference"
NEVER_DESCEND = {"feature_cache", "checkpoints"}
# Sweep parameters that only restate a row's own method/adaptation columns.
HP_IDENTITY_KEYS = {"acquisition.method", "acquisition.methods", "adaptation"}
LINE_KEY = ("dataset", "backbone", "finetune", "adaptation", "method", "delta_label", "hp")
SUMMARY_IDENTITY = LINE_KEY + ("budget_unit", "nominal_budget")
DUPLICATE_KEY = LINE_KEY + ("fold", "seed", "budget_unit", "nominal_budget")
LABEL_SETTINGS = ("single", "multi")
# Lines of this method are always drawn with --top-k, as the baseline the others are read against.
BASELINE_METHOD = "random"
# --select copies the winning run dirs into <output>/<method>_<metric>_best/; discovery never enters these.
BEST_SUFFIX = "_best"
METHOD_ALIASES = {"margin": "min_margin", "entropy": "max_entropy", "least_confidence": "uncertainty",
                  "kcenter": "core_set", "k_center": "core_set", "maxherding": "max_herding"}


@dataclass
class RunRecord:
    path: Path
    methods: list[str]
    adaptation: str | None
    hp: dict
    label_setting: str | None
    incomplete: bool
    rows: list[dict] = field(default_factory=list)
    reference_rows: list[dict] = field(default_factory=list)


@dataclass
class Collection:
    runs: list[RunRecord]
    rows: list[dict]
    reference_rows: list[dict]
    skipped: list[tuple[str, str]]
    warnings: list[str]
    best_selection: list[str] = field(default_factory=list)  # report lines written by --select


def normalize_method(name: Any) -> str:
    return str(name).lower().replace("-", "_")


def label_setting_from_task(task: Any) -> str | None:
    value = str(task.get("task") if isinstance(task, dict) else task or "").lower()
    if value.endswith("multiclass"):
        return "single"
    if value.endswith("multilabel"):
        return "multi"
    return None


def hp_key(parameters: Any) -> str:
    """Canonical JSON of the swept parameters that are not method/adaptation."""
    if isinstance(parameters, str):
        try:
            parameters = json.loads(parameters) if parameters.strip() else {}
        except json.JSONDecodeError:
            parameters = {}
    if not isinstance(parameters, dict):
        parameters = {}
    return json.dumps({key: value for key, value in parameters.items() if key not in HP_IDENTITY_KEYS},
                      sort_keys=True, default=str)


def finetune_label(datasets: Any) -> str | None:
    """``fsd50k`` (or ``a+b``) for rows of a finetune-source checkpoint, else None."""
    if isinstance(datasets, str):
        try:
            datasets = json.loads(datasets)
        except json.JSONDecodeError:
            datasets = [datasets]
    if not datasets:
        return None
    return "+".join(sorted(str(item.get("dataset") if isinstance(item, dict) else item) for item in datasets))


def discover_runs(base_dir: Path, recursive: bool = False) -> list[Path]:
    """Run directories under ``base_dir``: direct children, or any depth with ``recursive``."""
    base_dir = Path(base_dir)
    if not recursive:
        return sorted(path for path in base_dir.iterdir() if path.is_dir() and RUN_DIR_PATTERN.match(path.name))
    found = []
    for current, directories, _ in os.walk(base_dir):
        keep = []
        for name in sorted(directories):
            if name in NEVER_DESCEND or name.endswith(BEST_SUFFIX):
                continue
            if RUN_DIR_PATTERN.match(name):
                found.append(Path(current) / name)  # a run dir never holds other runs
            else:
                keep.append(name)
        directories[:] = keep
    return sorted(found)


def _decode_csv_cell(value: str) -> Any:
    if value == "":
        return None
    try:
        return json.loads(value)
    except (json.JSONDecodeError, ValueError):
        return value


def read_score_rows(run_dir: Path) -> list[dict] | None:
    """Rows from ``scores.jsonl`` (native types), else ``scores.csv`` with JSON cells decoded."""
    jsonl = run_dir / "scores.jsonl"
    if jsonl.is_file():
        return [json.loads(line) for line in jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    table = run_dir / "scores.csv"
    if table.is_file():
        with table.open(encoding="utf-8", newline="") as stream:
            return [{key: _decode_csv_cell(value) for key, value in row.items()} for row in csv.DictReader(stream)]
    return None


def _delta_label(row: dict) -> Any:
    selection = row.get("delta_selection")
    if isinstance(selection, dict) and selection.get("delta_mode") == "automatic":
        return "auto"
    if isinstance(selection, dict) and selection.get("delta_mode") == "purity_tuned":
        return "tuned"
    return row.get("delta")


def load_run(run_dir: Path, include_incomplete: bool, warnings: list[str],
             skipped: list[tuple[str, str]]) -> RunRecord | None:
    metadata_path = run_dir / "run.json"
    metadata = None
    if metadata_path.is_file():
        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            skipped.append((str(run_dir), f"run.json is not valid JSON ({exc})"))
            return None
        if not isinstance(metadata, dict) or "config" not in metadata or "metadata_schema_version" not in metadata:
            reason = ("run.json holds feature-extraction metadata, not an experiment record"
                      if isinstance(metadata, dict) and ("feature_cache_complete" in metadata or "feature_cache_identity" in metadata)
                      else "run.json has no config/metadata_schema_version")
            skipped.append((str(run_dir), reason))
            return None
    elif not include_incomplete:
        skipped.append((str(run_dir), "run.json missing (run still running or crashed); use --include-incomplete to show it"))
        return None
    rows = read_score_rows(run_dir)
    if not rows:
        skipped.append((str(run_dir), "no scores.jsonl or scores.csv rows"))
        return None
    reference_rows = [row for row in rows if normalize_method(row.get("method")) == REFERENCE_METHOD]
    method_rows = [row for row in rows if normalize_method(row.get("method")) != REFERENCE_METHOD]
    if metadata is not None:
        config = metadata.get("config") or {}
        acquisition = config.get("acquisition") or {}
        methods = [normalize_method(value) for value in (acquisition.get("methods") or [acquisition.get("method", "random")])]
        adaptation = config.get("adaptation")
        hp = (config.get("sweep_job") or {}).get("parameters") or {}
        setting = label_setting_from_task(metadata.get("objective"))
        incomplete = False
    else:
        methods = sorted({normalize_method(row.get("method")) for row in method_rows})
        adaptation = method_rows[0].get("adaptation") if method_rows else None
        hp = next((row["hp"] for row in method_rows if row.get("hp")), {})
        setting = None
        incomplete = True
        warnings.append(f"{run_dir}: run.json missing; methods taken from rows and the run is marked incomplete")
    if setting is None:
        setting = next((label_setting_from_task(row.get("objective")) for row in rows
                        if label_setting_from_task(row.get("objective"))), None)
    kept = [row for row in method_rows if normalize_method(row.get("method")) in methods]
    dropped = len(method_rows) - len(kept)
    if dropped:
        unexpected = sorted({str(row.get("method")) for row in method_rows} - set(methods))
        warnings.append(f"{run_dir}: dropped {dropped} row(s) whose method {unexpected} is not in run.json methods {methods}")
    key = hp_key(hp)
    for row in kept + reference_rows:
        row["run_dir"] = str(run_dir)
        row["hp"] = key
        row["finetune"] = finetune_label(row.get("finetune_datasets"))
        row["delta_label"] = _delta_label(row)
        row["incomplete"] = incomplete
        row["label_setting"] = setting
        row["method"] = normalize_method(row.get("method"))
    return RunRecord(run_dir, methods, adaptation, hp, setting, incomplete, kept, reference_rows)


def _load_hp_selection(base_dir: Path) -> list[dict] | None:
    path = base_dir / "hp_selection.csv"
    if not path.is_file():
        return None
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def _apply_hp_selection(rows: list[dict], selection: list[dict], warnings: list[str]) -> list[dict]:
    """Keep only rows of the setting chosen per method (and per fold / delta when listed)."""
    chosen = set()
    for item in selection:
        fold = item.get("fold") or None
        # select-hps writes delta_label; an absent column matches any delta.
        delta = (json.dumps(_decode_csv_cell(item["delta_label"]), sort_keys=True, default=str)
                 if "delta_label" in item else None)
        chosen.add((str(item.get("dataset")), str(item.get("backbone")), str(item.get("finetune") or None),
                    str(item.get("adaptation")), normalize_method(item.get("method")), hp_key(item.get("hp", "")),
                    fold, delta))
    kept = []
    for row in rows:
        base = (str(row.get("dataset")), str(row.get("backbone")), str(row.get("finetune")),
                str(row.get("adaptation")), row.get("method"), row.get("hp"))
        delta = json.dumps(row.get("delta_label"), sort_keys=True, default=str)
        if any(base + (fold, row_delta) in chosen for fold in (None, str(row.get("fold")))
               for row_delta in (None, delta)):
            kept.append(row)
    warnings.append(f"hp_selection.csv found: drawing only the selected settings ({len(kept)} of {len(rows)} rows kept)")
    return kept


def collect(base_dir: Path, *, recursive: bool = False, include_incomplete: bool = False,
            label_setting: str | None = None, apply_selection: bool = True) -> Collection:
    base_dir = Path(base_dir).expanduser().resolve()
    if not base_dir.is_dir():
        raise FileNotFoundError(f"base directory does not exist: {base_dir}")
    if label_setting is not None and label_setting not in LABEL_SETTINGS:
        raise ValueError("label_setting must be 'single' or 'multi'")
    warnings: list[str] = []
    skipped: list[tuple[str, str]] = []
    runs = []
    for path in discover_runs(base_dir, recursive):
        run = load_run(path, include_incomplete, warnings, skipped)
        if run is None:
            continue
        if label_setting is not None and run.label_setting not in (label_setting, None):
            skipped.append((str(path), f"label setting {run.label_setting!r} differs from --label-setting {label_setting}"))
            warnings.append(f"{path}: skipped, label setting {run.label_setting} != {label_setting}")
            continue
        runs.append(run)
    if label_setting is None:
        settings = {run.label_setting for run in runs if run.label_setting}
        if len(settings) > 1:
            raise ValueError(f"runs mix label settings {sorted(settings)}; pass --label-setting single or multi")
    rows = [row for run in runs for row in run.rows]
    reference_rows = [row for run in runs for row in run.reference_rows]
    owners: dict[tuple, str] = {}
    for row in rows:
        key = tuple(json.dumps(row.get(name), sort_keys=True, default=str) for name in DUPLICATE_KEY)
        if key in owners and owners[key] != row["run_dir"]:
            raise ValueError(
                "duplicate (fold, seed, budget) rows for the same setting in two run directories: "
                f"{owners[key]} and {row['run_dir']} (method={row.get('method')}, fold={row.get('fold')}, "
                f"seed={row.get('seed')}, budget={row.get('nominal_budget')} {row.get('budget_unit')})")
        owners[key] = row["run_dir"]
    selection = _load_hp_selection(base_dir) if apply_selection else None
    if selection is not None:
        rows = _apply_hp_selection(rows, selection, warnings)
    return Collection(runs, rows, reference_rows, skipped, warnings)


def metrics_to_plot(dataset: str, label_setting: str | None, rows: list[dict],
                    requested: list[str] | None) -> list[str]:
    """Explicit ``--metric`` list, else the registry/label-setting defaults."""
    if requested:
        return list(dict.fromkeys(requested))
    spec = get_spec(dataset)
    setting = label_setting or (spec.label_setting if spec else None)
    if spec is not None and spec.label_setting == setting:
        metrics = list(spec.metrics)
    elif setting == "multi":
        metrics = list(MULTI_LABEL_METRICS)
    elif setting == "single":
        metrics = list(SINGLE_LABEL_METRICS)
    else:
        metrics = ["mAP"]
    if setting == "multi":
        metrics += [name for name in SEGMENT_METRICS if name not in metrics]
        present = {key for row in rows for key in row}
        metrics = [name for name in metrics if name not in SEGMENT_METRICS or name in present]
    return metrics


def _legend(line: dict, incomplete: bool) -> str:
    label = f"{line['method']} / {line['adaptation']}"
    if line.get("finetune"):
        label = f"{line['method']} / {line['backbone']}+ft:{line['finetune']} / {line['adaptation']}"
    if line.get("delta_label") is not None:
        label += f" delta={line['delta_label']}"
    hp = json.loads(line.get("hp") or "{}")
    if hp:
        label += " " + ", ".join(f"{key}={value}" for key, value in sorted(hp.items()))
    return label + (" [incomplete]" if incomplete else "")


def _safe(value: Any) -> str:
    return re.sub(r"[^a-zA-Z0-9_.-]+", "_", str(value))


def line_score(points: list[dict], metric: str) -> float:
    """Mean of a line's per-budget means: its area under the learning curve, one weight per budget."""
    values = [float(item[f"{metric}_mean"]) for item in points
              if isinstance(item.get(f"{metric}_mean"), (int, float)) and math.isfinite(float(item[f"{metric}_mean"]))]
    return float(np.mean(values)) if values else math.nan


def select_top_k(lines: dict[tuple, list[dict]], metric: str, top_k: int | None) -> tuple[dict[tuple, list[dict]], list[str]]:
    """Keep every ``random`` line plus the ``top_k`` best other lines by :func:`line_score`.

    Lines without a finite score rank last. Ties break on the line key, so the choice is deterministic.
    Returns the kept lines and one report entry per kept line.
    """
    if top_k is None:
        return lines, []
    method_index = LINE_KEY.index("method")
    is_baseline = {key: json.loads(key[method_index]) == BASELINE_METHOD for key in lines}
    scores = {key: line_score(points, metric) for key, points in lines.items()}
    sign = 1.0 if metric in LOWER_IS_BETTER else -1.0
    ranked = sorted((key for key in lines if not is_baseline[key]),
                    key=lambda key: (math.isnan(scores[key]), sign * scores[key] if not math.isnan(scores[key]) else 0.0, key))
    kept = [key for key in lines if is_baseline[key]] + ranked[:top_k]
    notes = [f"{'baseline' if is_baseline[key] else f'#{ranked.index(key) + 1}'}: "
             f"{_legend(lines[key][0], False)} (mean {metric} = {scores[key]:.4f})" for key in kept]
    return {key: lines[key] for key in kept}, notes


def _line_key(item: dict) -> tuple:
    return tuple(json.dumps(item.get(name), sort_keys=True, default=str) for name in LINE_KEY)


def select_best(collection: Collection, summary: list[dict], method: str, metric: str, output: Path) -> Path:
    """Copy the run dir(s) of ``method``'s best configuration for ``metric`` to ``<output>/<method>_<metric>_best``.

    A configuration is one plotted line (adaptation, delta/sigma, swept hp, backbone, finetune source).
    Lines are ranked by :func:`line_score`. Fails when every configuration has the same learning curve.
    The run directories are copied unchanged; ``best_selection.json`` next to them records the ranking.
    """
    method = METHOD_ALIASES.get(normalize_method(method), normalize_method(method))
    lines: dict[tuple, list[dict]] = {}
    for item in summary:
        if item.get("method") == method and isinstance(item.get(f"{metric}_mean"), (int, float)):
            lines.setdefault(_line_key(item), []).append(item)
    if not lines:
        found = sorted({str(item.get("method")) for item in summary})
        raise ValueError(f"no {method!r} configurations with metric {metric!r}; methods found: {', '.join(found) or 'none'}")
    datasets = {item.get("dataset") for points in lines.values() for item in points}
    if len(datasets) > 1:
        raise ValueError(f"{method} runs span datasets {sorted(map(str, datasets))}; point --base-dir at one dataset")
    curves = {key: tuple(sorted((float(item["mean_actual_queries"]), float(item[f"{metric}_mean"])) for item in points))
              for key, points in lines.items()}
    if len(lines) > 1 and len(set(curves.values())) == 1:
        raise ValueError(f"all {len(lines)} {method} configs returned the same {metric} stats; there is no best one")
    scores = {key: line_score(points, metric) for key, points in lines.items()}
    sign = 1.0 if metric in LOWER_IS_BETTER else -1.0
    ranked = sorted(lines, key=lambda key: (math.isnan(scores[key]), sign * scores[key] if not math.isnan(scores[key]) else 0.0, key))
    best = ranked[0]
    if math.isnan(scores[best]):
        raise ValueError(f"no {method} configuration has a finite {metric}")
    tied = [key for key in ranked[1:] if scores[key] == scores[best]]
    run_dirs = sorted({row["run_dir"] for row in collection.rows if _line_key(row) == best})
    target = output / f"{_safe(method)}_{_safe(metric)}{BEST_SUFFIX}"
    if target.exists():
        shutil.rmtree(target)
    target.mkdir(parents=True)
    for run_dir in run_dirs:
        shutil.copytree(run_dir, target / Path(run_dir).name)
    ranking = [{"rank": index + 1, "config": _legend(lines[key][0], False), "score": scores[key],
                "hp": json.loads(lines[key][0].get("hp") or "{}"), "delta": lines[key][0].get("delta_label"),
                "adaptation": lines[key][0].get("adaptation"), "backbone": lines[key][0].get("backbone"),
                "run_dirs": sorted({row["run_dir"] for row in collection.rows if _line_key(row) == key})}
               for index, key in enumerate(ranked)]
    (target / "best_selection.json").write_text(json.dumps(
        {"method": method, "metric": metric, "score": f"mean of {metric}_mean over budgets",
         "lower_is_better": metric in LOWER_IS_BETTER, "best": ranking[0], "ranking": ranking}, indent=2, default=str),
        encoding="utf-8")
    collection.best_selection += [f"{method} by {metric}: best of {len(lines)} configs is "
                                  f"`{ranking[0]['config']}` (mean {metric} = {scores[best]:.4f})",
                                  f"copied {', '.join(f'`{Path(path).name}`' for path in run_dirs)} to `{target}`"]
    if tied:
        message = (f"{method} by {metric}: {len(tied)} other config(s) tie the best score; "
                   f"kept the first by line key: {', '.join(_legend(lines[key][0], False) for key in tied)}")
        collection.warnings.append(message)
    return target


def _plot(output: Path, dataset: str, backbone: str, metric: str, summary: list[dict],
          rows: list[dict], references: list[dict], top_k: int | None = None,
          notes: list[str] | None = None) -> Path | None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    lines: dict[tuple, list[dict]] = {}
    for item in summary:
        if item.get(f"{metric}_mean") is None:
            continue
        lines.setdefault(tuple(json.dumps(item.get(name), sort_keys=True, default=str) for name in LINE_KEY), []).append(item)
    total = len(lines)
    lines, kept_notes = select_top_k(lines, metric, top_k)
    if notes is not None and kept_notes:
        notes.append(f"{dataset} / {backbone} / {metric}: {len(lines)} of {total} lines")
        notes.extend(f"  - {note}" for note in kept_notes)
    if not lines:
        return None
    incomplete_lines = {tuple(json.dumps(row.get(name), sort_keys=True, default=str) for name in LINE_KEY)
                        for row in rows if row.get("incomplete")}
    figure, axis = plt.subplots(figsize=(9, 5.5))
    colors = plt.get_cmap("tab20" if len(lines) > 10 else "tab10")
    for index, (key, points) in enumerate(sorted(lines.items())):
        points = sorted(points, key=lambda item: item["mean_actual_queries"])
        x = np.asarray([item["mean_actual_queries"] for item in points], dtype=float)
        y = np.asarray([item[f"{metric}_mean"] for item in points], dtype=float)
        spread = np.asarray([item.get(f"{metric}_sem", 0.0) or 0.0 for item in points], dtype=float)
        color = colors(index % colors.N)
        axis.plot(x, y, marker="o", markersize=3, color=color, label=_legend(points[0], key in incomplete_lines))
        axis.fill_between(x, y - spread, y + spread, color=color, alpha=0.15, linewidth=0)
    reference_values = [float(row[metric]) for row in references
                        if isinstance(row.get(metric), (int, float)) and math.isfinite(float(row[metric]))]
    if reference_values:
        axis.axhline(float(np.mean(reference_values)), color="black", linestyle="--", linewidth=1,
                     label="full-label reference (context only)")
    ylabel = metric
    if metric in LOWER_IS_BETTER:
        axis.invert_yaxis()
        ylabel += " (lower is better)"
    axis.set_xlabel("Actual queried examples (mean over seeds and folds)")
    axis.set_ylabel(ylabel)
    selection = f", top {top_k} + {BASELINE_METHOD}" if top_k is not None else ""
    axis.set_title(f"{dataset} / {backbone} / {metric}  (mean +/- 1 SEM{selection})")
    axis.grid(alpha=0.25)
    axis.legend(fontsize="x-small", loc="best")
    figure.tight_layout()
    suffix = f"_top{top_k}" if top_k is not None else ""
    path = output / f"summary_{_safe(dataset)}_{_safe(backbone)}_{_safe(metric)}{suffix}.png"
    figure.savefig(path, dpi=160)
    plt.close(figure)
    return path


def _report(collection: Collection, figures: list[Path], metric_plan: dict, output: Path,
            top_k_notes: list[str] | None = None) -> str:
    lines = ["# Cross-run summary", "", f"Output: `{output}`", "",
             f"## Runs included ({len(collection.runs)})", "",
             "| Run | Methods | Adaptation | hp | Label setting | Status | Rows |", "|---|---|---|---|---|---|---:|"]
    for run in collection.runs:
        lines.append(f"| `{run.path.name}` | {', '.join(run.methods)} | {run.adaptation} | "
                     f"`{hp_key(run.hp)}` | {run.label_setting} | {'incomplete' if run.incomplete else 'complete'} | {len(run.rows)} |")
    lines += ["", f"## Runs skipped ({len(collection.skipped)})", ""]
    lines += [f"- `{path}`: {reason}" for path, reason in collection.skipped] or ["- none"]
    lines += ["", "## Metrics graphed", ""]
    lines += [f"- {dataset} / {backbone}: {', '.join(metrics)}" for (dataset, backbone), metrics in sorted(metric_plan.items())] or ["- none"]
    lines += ["", f"## Figures ({len(figures)})", ""]
    lines += [f"- `{path.name}`" for path in figures] or ["- none"]
    if top_k_notes:
        lines += ["", f"## Top-k lines (ranked by mean over budgets; `{BASELINE_METHOD}` always kept)", ""]
        lines += [f"- {note}" if not note.startswith("  ") else note for note in top_k_notes]
    if collection.best_selection:
        lines += ["", "## Best configuration (`--select`)", ""]
        lines += [f"- {note}" for note in collection.best_selection]
    lines += ["", f"## Warnings ({len(collection.warnings)})", ""]
    lines += [f"- {warning}" for warning in collection.warnings] or ["- none"]
    return "\n".join(lines) + "\n"


def summarize(base_dir: Path, output: Path | None = None, *, label_setting: str | None = None,
              metrics: list[str] | None = None, recursive: bool = False,
              include_incomplete: bool = False, plots: bool = True, top_k: int | None = None,
              select_method: str | None = None, select_metric: str | None = None) -> Path:
    """Write cross-run CSVs, figures and ``report.md``; return the output directory.

    With ``top_k``, each figure draws only the ``top_k`` best lines for its metric (mean over budgets)
    plus every ``random`` line, and is saved as ``summary_..._top<k>.png``. CSVs keep every line.
    With ``select_method`` and ``select_metric``, the best configuration of that method is copied to
    ``<output>/<method>_<metric>_best`` (see :func:`select_best`).
    """
    if top_k is not None and top_k < 1:
        raise ValueError("top_k must be a positive integer")
    if (select_method is None) != (select_metric is None):
        raise ValueError("--select and --by must be given together")
    base_dir = Path(base_dir).expanduser().resolve()
    output = ensure_outside_repo(Path(output) if output else base_dir / "summary")
    collection = collect(base_dir, recursive=recursive, include_incomplete=include_incomplete,
                         label_setting=label_setting)
    output.mkdir(parents=True, exist_ok=True)
    all_rows = collection.rows + collection.reference_rows
    if all_rows:
        _write_csv(output / "combined_scores.csv", all_rows)
    summary = _aggregate(collection.rows, SUMMARY_IDENTITY) if collection.rows else []
    reference_summary = _aggregate(collection.reference_rows, SUMMARY_IDENTITY) if collection.reference_rows else []
    if summary or reference_summary:
        _write_csv(output / "combined_summary.csv", summary + reference_summary)
    figures: list[Path] = []
    top_k_notes: list[str] = []
    metric_plan: dict[tuple, list[str]] = {}
    groups = sorted({(str(row.get("dataset")), str(row.get("backbone"))) for row in collection.rows})
    for dataset, backbone in groups:
        group_rows = [row for row in collection.rows if (str(row.get("dataset")), str(row.get("backbone"))) == (dataset, backbone)]
        group_summary = [item for item in summary if (str(item.get("dataset")), str(item.get("backbone"))) == (dataset, backbone)]
        group_references = [row for row in collection.reference_rows
                            if (str(row.get("dataset")), str(row.get("backbone"))) == (dataset, backbone)]
        settings = {row.get("label_setting") for row in group_rows if row.get("label_setting")}
        setting = label_setting or (next(iter(settings)) if len(settings) == 1 else None)
        chosen = metrics_to_plot(dataset, setting, group_rows, metrics)
        metric_plan[(dataset, backbone)] = chosen
        run_dirs = sorted({row["run_dir"] for row in group_rows})
        for metric in chosen:
            missing = [path for path in run_dirs
                       if not any(row["run_dir"] == path and row.get(metric) is not None for row in group_rows)]
            if missing:
                collection.warnings.append(f"{dataset}/{backbone}: metric {metric!r} missing in {len(missing)} run(s), "
                                           f"which get no line: {', '.join(Path(path).name for path in missing)}")
            if plots:
                path = _plot(output, dataset, backbone, metric, group_summary, group_rows, group_references,
                             top_k=top_k, notes=top_k_notes)
                if path is not None:
                    figures.append(path)
    if not collection.rows:
        collection.warnings.append("no score rows were collected; nothing to plot")
    if select_method is not None:
        select_best(collection, summary, select_method, select_metric, output)
    atomic_write_text(output / "report.md", _report(collection, figures, metric_plan, output, top_k_notes))
    return output
