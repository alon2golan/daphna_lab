"""Leak-free hyperparameter selection over the runs under a base directory.

``python -m audio_embeddings select-hps --base-dir DIR`` discovers runs exactly
as ``summarize`` does. For every (dataset, backbone, adaptation, method) and
outer fold, each setting (the swept ``hp`` plus ProbCover/MaxHerding
``delta_label``) is scored by the area under its *validation* learning curve:
the mean over budgets of the seed-mean ``val_<metric>``. The best setting is
chosen per fold, and its test rows are reported. Test columns never enter the
choice; ``hp_grid.csv`` shows them only as a diagnostic.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from ..data.registry import LOWER_IS_BETTER, get_spec
from ..paths import ensure_outside_repo
from ..io_utils import atomic_write_text
from .reporting import _aggregate, _write_csv
from .summarize import SUMMARY_IDENTITY, collect

GROUP_KEY = ("dataset", "backbone", "finetune", "adaptation", "method", "fold")
BUDGET_KEY = ("budget_unit", "nominal_budget")


def _finite(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    value = float(value)
    return value if math.isfinite(value) else None


def _label(value: Any) -> str:
    return json.dumps(value, sort_keys=True, default=str)


def default_metric(dataset: str) -> str:
    spec = get_spec(dataset)
    return spec.metrics[0] if spec is not None else "mAP"


def _setting_scores(rows: list[dict], metric: str) -> dict[tuple, dict[tuple, float]]:
    """setting -> budget -> mean over seeds of ``val_<metric>``."""
    per_budget: dict[tuple, dict[tuple, list[float]]] = {}
    for row in rows:
        value = _finite(row.get(f"val_{metric}"))
        if value is None:
            continue
        setting = (row.get("hp") or "{}", _label(row.get("delta_label")))
        budget = tuple(_label(row.get(name)) for name in BUDGET_KEY)
        per_budget.setdefault(setting, {}).setdefault(budget, []).append(value)
    return {setting: {budget: float(np.mean(values)) for budget, values in budgets.items()}
            for setting, budgets in per_budget.items()}


def select(rows: list[dict], metric: str | None = None) -> tuple[list[dict], list[dict], list[str]]:
    """Return (selection, grid, warnings). Only ``val_*`` columns influence ``selection``."""
    warnings: list[str] = []
    groups: dict[tuple, list[dict]] = {}
    for row in rows:
        groups.setdefault(tuple(str(row.get(name)) for name in GROUP_KEY), []).append(row)
    selection, grid = [], []
    for key, group_rows in sorted(groups.items()):
        identity = dict(zip(GROUP_KEY, key))
        identity["finetune"] = None if identity["finetune"] == "None" else identity["finetune"]
        name = metric or default_metric(identity["dataset"])
        scores = _setting_scores(group_rows, name)
        if not scores:
            warnings.append(f"{'/'.join(key)}: no val_{name} values (configure validation: in the run); not selected")
            continue
        common = set.intersection(*(set(budgets) for budgets in scores.values()))
        if not common:
            warnings.append(f"{'/'.join(key)}: settings share no budget with val_{name}; not selected")
            continue
        if any(set(budgets) != common for budgets in scores.values()):
            warnings.append(f"{'/'.join(key)}: settings cover different budgets; compared on the {len(common)} shared ones")
        lower = name in LOWER_IS_BETTER
        area = {setting: float(np.mean([budgets[budget] for budget in common])) for setting, budgets in scores.items()}
        # Best area; ties go to the lexicographically first setting so the choice is deterministic.
        best = sorted(area, key=lambda setting: ((area[setting] if lower else -area[setting]), setting))[0]
        budgets_text = ";".join(str(value) for value in sorted((json.loads(budget[1]) for budget in common), key=float))
        hp_values = json.loads(best[0] or "{}")
        selection.append({**identity, "hp": best[0], "delta_label": json.loads(best[1]),
                          "selection_metric": f"val_{name}", "selection_rule": "lower_is_better" if lower else "higher_is_better",
                          "val_score": area[best], "settings_compared": len(area), "budgets": budgets_text,
                          **{f"param:{param}": value for param, value in sorted(hp_values.items())}})
        for setting, value in sorted(area.items()):
            test_values = [_finite(row.get(name)) for row in group_rows
                           if (row.get("hp") or "{}", _label(row.get("delta_label"))) == setting
                           and tuple(_label(row.get(field)) for field in BUDGET_KEY) in common]
            test_values = [item for item in test_values if item is not None]
            grid.append({**identity, "hp": setting[0], "delta_label": json.loads(setting[1]),
                         "selected": setting == best, f"val_{name}_area": value,
                         f"test_{name}_mean_diagnostic_only": float(np.mean(test_values)) if test_values else None})
    return selection, grid, warnings


def _selected_rows(rows: list[dict], selection: list[dict]) -> list[dict]:
    chosen = {tuple(str(item.get(name)) for name in GROUP_KEY) + (item["hp"], _label(item["delta_label"]))
              for item in selection}
    return [row for row in rows
            if tuple(str(row.get(name)) for name in GROUP_KEY) + (row.get("hp") or "{}", _label(row.get("delta_label")))
            in chosen]


def select_hps(base_dir: Path, output: Path | None = None, *, metric: str | None = None,
               recursive: bool = False, include_incomplete: bool = False,
               label_setting: str | None = None) -> Path:
    """Write ``hp_selection.csv``, ``hp_selected_scores.csv``, ``hp_selected_rows.csv`` and ``hp_grid.csv``.

    The default output is ``base_dir`` itself, so a later ``summarize`` run
    there draws only the selected settings.
    """
    base_dir = Path(base_dir).expanduser().resolve()
    output = ensure_outside_repo(Path(output) if output else base_dir)
    collection = collect(base_dir, recursive=recursive, include_incomplete=include_incomplete,
                         label_setting=label_setting, apply_selection=False)
    selection, grid, warnings = select(collection.rows, metric)
    if not selection:
        raise ValueError("no setting could be selected: no run has val_<metric> columns. "
                         "Add a validation: block to the run config. " + " ".join(warnings))
    output.mkdir(parents=True, exist_ok=True)
    _write_csv(output / "hp_selection.csv", selection)
    _write_csv(output / "hp_grid.csv", grid)
    chosen_rows = _selected_rows(collection.rows, selection)
    _write_csv(output / "hp_selected_rows.csv", chosen_rows)
    _write_csv(output / "hp_selected_scores.csv",
               _aggregate(chosen_rows, tuple(name for name in SUMMARY_IDENTITY if name not in {"hp", "delta_label"})))
    lines = ["# Hyperparameter selection", "",
             "Chosen per (dataset, backbone, adaptation, method, fold) by the mean over budgets of the "
             "seed-mean validation metric. Test metrics were not used.", "",
             "| Dataset | Backbone | Adaptation | Method | Fold | hp | delta | Selection metric | Validation score | Settings |",
             "|---|---|---|---|---|---|---|---|---:|---:|"]
    for item in selection:
        lines.append(f"| {item['dataset']} | {item['backbone']} | {item['adaptation']} | {item['method']} | {item['fold']} | "
                     f"`{item['hp']}` | {item['delta_label']} | {item['selection_metric']} | {item['val_score']:.4f} | "
                     f"{item['settings_compared']} |")
    lines += ["", f"## Warnings ({len(warnings) + len(collection.warnings)})", ""]
    lines += [f"- {warning}" for warning in warnings + collection.warnings] or ["- none"]
    atomic_write_text(output / "hp_selection.md", "\n".join(lines) + "\n")
    return output
