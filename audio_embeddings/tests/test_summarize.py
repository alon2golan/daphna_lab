"""Cross-run summary: discovery, validation warnings, metric selection and CSV contents."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest

from audio_embeddings.data.registry import MULTI_LABEL_METRICS, SEGMENT_METRICS, SINGLE_LABEL_METRICS
from audio_embeddings.evaluation.reporting import _write_csv
from audio_embeddings.evaluation.summarize import collect, discover_runs, metrics_to_plot, summarize

FOLDS, SEEDS, BUDGETS = ("fold1", "fold2"), (42, 43), (5, 10)


def _rows(dataset, backbone, method, adaptation, task="multiclass", offset=0.0, delta=None,
          multilabel_extra=False):
    rows = []
    for fold in FOLDS:
        for seed in SEEDS:
            for budget in BUDGETS:
                value = 0.3 + 0.02 * budget + 0.01 * (seed - 42) + offset
                row = {"dataset": dataset, "backbone": backbone, "adaptation": adaptation, "method": method,
                       "delta": delta, "fold": fold, "seed": seed, "budget_unit": "percent",
                       "nominal_budget": budget, "nominal_query_target": budget * 8,
                       "actual_queries": budget * 8, "objective": {"task": task}, "mAP": value, "macro_ap": value,
                       "macro_f1": value - 0.05, "F1": value - 0.05, "classes": ["a", "b"]}
                if task == "multiclass":
                    row.update(accuracy=value + 0.01, balanced_accuracy=value)
                else:
                    row.update(micro_f1=value - 0.02, class_coverage=1.0)
                    if multilabel_extra:
                        row.update(segment_er=1 - value, segment_f_score=value)
                rows.append(row)
    return rows


def _reference(dataset, backbone, task="multiclass", value=0.9):
    return [{"dataset": dataset, "backbone": backbone, "adaptation": "frozen_representation_full_label_reference",
             "method": "full_label_supervised_reference", "reference_type": "context_only", "delta": None,
             "fold": fold, "seed": 42, "budget_unit": "count", "nominal_budget": 1600, "actual_queries": 1600,
             "objective": {"task": task}, "mAP": value, "accuracy": value, "macro_f1": value,
             "balanced_accuracy": value} for fold in FOLDS]


def _run(base: Path, name: str, rows: list[dict], methods=None, adaptation="frozen_representation",
         hp=None, task="multiclass", run_json=True, csv_only=False) -> Path:
    path = base / name
    path.mkdir(parents=True)
    if csv_only:
        _write_csv(path / "scores.csv", rows)
    else:
        (path / "scores.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    if run_json:
        acquisition = {"methods": methods} if methods and len(methods) > 1 else {"method": (methods or ["random"])[0]}
        config = {"acquisition": acquisition, "adaptation": adaptation}
        if hp is not None:
            config["sweep_job"] = {"index": 0, "parameters": hp, "scheduler": "slurm"}
        metadata = {"config": config, "metadata_schema_version": 2, "objective": {"task": task},
                    "acquisition_protocol": {"methods": methods}}
        (path / "run.json").write_text(json.dumps(metadata), encoding="utf-8")
    return path


@pytest.fixture
def base(tmp_path):
    base = tmp_path / "outputs"
    base.mkdir()
    # 1. complete run with two methods and the full-label reference
    _run(base, "esc50-ssast-aaaaaaaaaaaa",
         _rows("esc50", "ssast", "random", "frozen_representation")
         + _rows("esc50", "ssast", "probcover", "frozen_representation", offset=0.05, delta=0.25)
         + _reference("esc50", "ssast"), methods=["random", "probcover"])
    # 2. complete sweep run (one method, swept warm start)
    _run(base, "esc50-ssast-bbbbbbbbbbbb", _rows("esc50", "ssast", "margin", "linearprob", offset=0.02),
         methods=["margin"], adaptation="linearprob",
         hp={"acquisition.method": "margin", "acquisition.initial_random_count": 5, "adaptation": "linearprob"})
    # 3. run without run.json (still running / crashed)
    _run(base, "esc50-ssast-cccccccccccc", _rows("esc50", "ssast", "core_set", "linearprob"),
         run_json=False)
    # 4. complete run whose feature_cache/run.json holds extraction metadata
    run = _run(base, "esc50-beats-dddddddddddd", _rows("esc50", "beats", "random", "linearprob"),
               methods=["random"], adaptation="linearprob")
    (run / "feature_cache").mkdir()
    (run / "feature_cache" / "run.json").write_text(json.dumps({"feature_cache_complete": True,
                                                                "feature_cache_identity": "x"}), encoding="utf-8")
    # 5. run with a row whose method is not in run.json
    _run(base, "esc50-beats-eeeeeeeeeeee",
         _rows("esc50", "beats", "typiclust", "linearprob") + _rows("esc50", "beats", "bald", "linearprob")[:1],
         methods=["typiclust"], adaptation="linearprob")
    # 6. a run dir whose top-level run.json is extraction metadata
    bad = base / "esc50-ssast-ffffffffffff"
    bad.mkdir()
    (bad / "run.json").write_text(json.dumps({"feature_cache_complete": True}), encoding="utf-8")
    # noise next to the run dirs
    (base / "job-0000.yaml").write_text("x: 1\n", encoding="utf-8")
    (base / "slurm").mkdir()
    return base


def _read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def test_discovery_skips_non_run_dirs(base):
    names = [path.name for path in discover_runs(base)]
    assert names == ["esc50-beats-dddddddddddd", "esc50-beats-eeeeeeeeeeee", "esc50-ssast-aaaaaaaaaaaa",
                     "esc50-ssast-bbbbbbbbbbbb", "esc50-ssast-cccccccccccc", "esc50-ssast-ffffffffffff"]


def test_recursive_discovery_never_enters_caches(base, tmp_path):
    nested = base / "sweep2" / "esc50-ssast-999999999999"
    nested.mkdir(parents=True)
    (base / "esc50-ssast-aaaaaaaaaaaa" / "checkpoints" / "esc50-ssast-888888888888").mkdir(parents=True)
    flat = {path.name for path in discover_runs(base)}
    deep = {path.name for path in discover_runs(base, recursive=True)}
    assert "esc50-ssast-999999999999" not in flat
    assert deep - flat == {"esc50-ssast-999999999999"}


def test_collect_validation_and_warnings(base):
    collection = collect(base)
    included = sorted(run.path.name for run in collection.runs)
    assert included == ["esc50-beats-dddddddddddd", "esc50-beats-eeeeeeeeeeee",
                        "esc50-ssast-aaaaaaaaaaaa", "esc50-ssast-bbbbbbbbbbbb"]
    skipped = dict((Path(path).name, reason) for path, reason in collection.skipped)
    assert "run.json missing" in skipped["esc50-ssast-cccccccccccc"]
    assert "feature-extraction metadata" in skipped["esc50-ssast-ffffffffffff"]
    assert any("dropped 1 row" in warning and "bald" in warning for warning in collection.warnings)
    two_methods = next(run for run in collection.runs if run.path.name == "esc50-ssast-aaaaaaaaaaaa")
    assert two_methods.methods == ["random", "probcover"]
    assert len(two_methods.rows) == 2 * len(FOLDS) * len(SEEDS) * len(BUDGETS)
    assert len(two_methods.reference_rows) == len(FOLDS)
    sweep = next(run for run in collection.runs if run.path.name == "esc50-ssast-bbbbbbbbbbbb")
    assert {row["hp"] for row in sweep.rows} == {json.dumps({"acquisition.initial_random_count": 5})}
    assert {row["hp"] for row in two_methods.rows} == {"{}"}


def test_include_incomplete(base):
    collection = collect(base, include_incomplete=True)
    run = next(run for run in collection.runs if run.path.name == "esc50-ssast-cccccccccccc")
    assert run.incomplete and run.methods == ["core_set"]
    assert any("incomplete" in warning for warning in collection.warnings)


def test_metric_selection():
    assert metrics_to_plot("esc50", "single", [], None) == list(SINGLE_LABEL_METRICS)
    assert metrics_to_plot("fsd50k", "multi", [], None) == list(MULTI_LABEL_METRICS)
    segment_rows = [{"segment_er": 0.5, "segment_f_score": 0.4}]
    assert metrics_to_plot("dcase2016-4", "multi", segment_rows, None) == list(MULTI_LABEL_METRICS + SEGMENT_METRICS)
    assert metrics_to_plot("unknown", "multi", segment_rows, None) == list(MULTI_LABEL_METRICS + SEGMENT_METRICS)
    assert metrics_to_plot("unknown", "multi", [{}], None) == list(MULTI_LABEL_METRICS)
    assert metrics_to_plot("esc50", "single", [], ["accuracy", "accuracy", "mAP"]) == ["accuracy", "mAP"]


def test_summarize_outputs(base, tmp_path):
    output = summarize(base, tmp_path / "summary")
    for dataset_backbone in ("esc50_ssast", "esc50_beats"):
        for metric in SINGLE_LABEL_METRICS:
            assert (output / f"summary_{dataset_backbone}_{metric}.png").is_file()
    combined = _read_csv(output / "combined_scores.csv")
    expected_rows = (2 + 1 + 1 + 1) * len(FOLDS) * len(SEEDS) * len(BUDGETS) + len(FOLDS)
    assert len(combined) == expected_rows
    assert {"run_dir", "hp"} <= set(combined[0])
    assert not any(row["method"] in {"bald", "core_set"} for row in combined)
    summary = _read_csv(output / "combined_summary.csv")
    random5 = next(row for row in summary if row["method"] == "random" and row["backbone"] == "ssast"
                   and float(row["nominal_budget"]) == 5)
    expected = np.mean([0.3 + 0.1 + 0.01 * (seed - 42) + 0.01 for _ in FOLDS for seed in SEEDS])
    assert float(random5["accuracy_mean"]) == pytest.approx(expected)
    assert int(random5["runs"]) == len(FOLDS) * len(SEEDS)
    assert float(random5["mean_actual_queries"]) == 40
    report = (output / "report.md").read_text(encoding="utf-8")
    assert "esc50-ssast-cccccccccccc" in report and "dropped 1 row" in report
    assert "Runs included (4)" in report


def test_csv_fallback(tmp_path):
    base = tmp_path / "out"
    base.mkdir()
    _run(base, "esc50-ssast-111111111111", _rows("esc50", "ssast", "random", "linearprob"),
         methods=["random"], adaptation="linearprob", csv_only=True)
    collection = collect(base)
    row = collection.rows[0]
    assert isinstance(row["seed"], int) and isinstance(row["objective"], dict) and isinstance(row["mAP"], float)
    assert row["delta"] is None


def test_mixed_label_settings(tmp_path):
    base = tmp_path / "out"
    base.mkdir()
    _run(base, "esc50-ssast-111111111111", _rows("esc50", "ssast", "random", "linearprob"),
         methods=["random"], adaptation="linearprob")
    _run(base, "fsd50k-ssast-222222222222", _rows("fsd50k", "ssast", "random", "linearprob", task="multilabel"),
         methods=["random"], adaptation="linearprob", task="multilabel")
    with pytest.raises(ValueError, match="--label-setting"):
        collect(base)
    multi = collect(base, label_setting="multi")
    assert [run.path.name for run in multi.runs] == ["fsd50k-ssast-222222222222"]
    assert any("skipped" in warning for warning in multi.warnings)
    output = summarize(base, tmp_path / "s", label_setting="multi")
    assert (output / "summary_fsd50k_ssast_micro_f1.png").is_file()
    assert not (output / "summary_esc50_ssast_accuracy.png").exists()


def test_identical_configs_pool_and_duplicates_fail(tmp_path):
    base = tmp_path / "out"
    base.mkdir()
    rows = _rows("esc50", "ssast", "random", "linearprob")
    first = [row for row in rows if row["seed"] == 42]
    second = [row for row in rows if row["seed"] == 43]
    _run(base, "esc50-ssast-111111111111", first, methods=["random"], adaptation="linearprob")
    _run(base, "esc50-ssast-222222222222", second, methods=["random"], adaptation="linearprob")
    output = summarize(base, tmp_path / "s")
    summary = _read_csv(output / "combined_summary.csv")
    assert {int(row["runs"]) for row in summary} == {len(FOLDS) * len(SEEDS)}  # seeds pooled across dirs
    _run(base, "esc50-ssast-333333333333", first[:1], methods=["random"], adaptation="linearprob")
    with pytest.raises(ValueError, match="esc50-ssast-111111111111.*esc50-ssast-333333333333"):
        collect(base)


def test_hp_selection_filters_lines(tmp_path):
    base = tmp_path / "out"
    base.mkdir()
    for name, count in (("esc50-ssast-111111111111", 1), ("esc50-ssast-222222222222", 5)):
        _run(base, name, _rows("esc50", "ssast", "margin", "linearprob", offset=count / 100),
             methods=["margin"], adaptation="linearprob",
             hp={"acquisition.method": "margin", "acquisition.initial_random_count": count})
    with (base / "hp_selection.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["dataset", "backbone", "adaptation", "method", "hp"])
        writer.writeheader()
        writer.writerow({"dataset": "esc50", "backbone": "ssast", "adaptation": "linearprob", "method": "margin",
                         "hp": json.dumps({"acquisition.initial_random_count": 5})})
    collection = collect(base)
    assert {row["hp"] for row in collection.rows} == {json.dumps({"acquisition.initial_random_count": 5})}


def test_top_k_keeps_best_lines_and_random(tmp_path):
    base = tmp_path / "out"
    base.mkdir()
    _run(base, "esc50-ssast-111111111111", _rows("esc50", "ssast", "random", "linearprob", offset=-0.10),
         methods=["random"], adaptation="linearprob")
    for index, (method, offset) in enumerate((("margin", 0.05), ("typiclust", 0.01), ("probcover", 0.08),
                                              ("core_set", -0.20))):
        _run(base, f"esc50-ssast-{index + 2:012d}", _rows("esc50", "ssast", method, "linearprob", offset=offset),
             methods=[method], adaptation="linearprob")
    output = summarize(base, tmp_path / "s", metrics=["accuracy"], top_k=2)
    assert (output / "summary_esc50_ssast_accuracy_top2.png").is_file()
    assert not (output / "summary_esc50_ssast_accuracy.png").exists()
    report = (output / "report.md").read_text(encoding="utf-8")
    top = report.split("## Top-k lines")[1].split("## Warnings")[0]
    assert "3 of 5 lines" in top
    assert "baseline: random" in top and "#1: probcover" in top and "#2: margin" in top
    assert "typiclust" not in top and "core_set" not in top
    summary = _read_csv(output / "combined_summary.csv")
    assert {row["method"] for row in summary} == {"random", "margin", "typiclust", "probcover", "core_set"}
    with pytest.raises(ValueError, match="top_k"):
        summarize(base, tmp_path / "s2", top_k=0)


def _herding_runs(base: Path, offsets: dict[float, float]) -> dict[float, Path]:
    paths = {}
    for index, (sigma, offset) in enumerate(offsets.items()):
        rows = _rows("esc50", "ssast", "max_herding", "linearprob", offset=offset, delta=sigma)
        paths[sigma] = _run(base, f"esc50-ssast-{index + 1:012d}", rows, methods=["max_herding"], adaptation="linearprob",
                            hp={"acquisition.method": "max_herding", "acquisition.sigma": sigma})
        (paths[sigma] / "checkpoints").mkdir()
        (paths[sigma] / "checkpoints" / "state.json").write_text("{}", encoding="utf-8")
    return paths


def test_select_copies_best_config(tmp_path):
    base = tmp_path / "out"
    base.mkdir()
    paths = _herding_runs(base, {0.1: 0.00, 0.25: 0.03, 0.5: 0.06})
    _run(base, "esc50-ssast-999999999999", _rows("esc50", "ssast", "random", "linearprob", offset=0.5),
         methods=["random"], adaptation="linearprob")
    output = summarize(base, base / "summary", metrics=["accuracy"], plots=False,
                       select_method="maxherding", select_metric="accuracy")
    target = output / "max_herding_accuracy_best"
    copied = sorted(path.name for path in target.iterdir())
    assert copied == ["best_selection.json", paths[0.5].name]
    original = sorted(str(path.relative_to(paths[0.5])) for path in paths[0.5].rglob("*"))
    assert sorted(str(path.relative_to(target / paths[0.5].name)) for path in (target / paths[0.5].name).rglob("*")) == original
    selection = json.loads((target / "best_selection.json").read_text(encoding="utf-8"))
    assert selection["best"]["hp"] == {"acquisition.sigma": 0.5}
    assert [item["hp"]["acquisition.sigma"] for item in selection["ranking"]] == [0.5, 0.25, 0.1]
    assert "max_herding by accuracy: best of 3 configs" in (output / "report.md").read_text(encoding="utf-8")
    # the copy is never discovered again, so a recursive summary sees no duplicate rows
    assert len(collect(base, recursive=True).runs) == 4
    # rerunning replaces the folder instead of failing
    summarize(base, base / "summary", metrics=["accuracy"], plots=False, select_method="max_herding", select_metric="accuracy")


def test_select_fails_when_all_configs_tie(tmp_path):
    base = tmp_path / "out"
    base.mkdir()
    _herding_runs(base, {0.1: 0.0, 0.25: 0.0, 0.5: 0.0})
    with pytest.raises(ValueError, match="all 3 max_herding configs returned the same accuracy stats"):
        summarize(base, tmp_path / "s", metrics=["accuracy"], plots=False,
                  select_method="max_herding", select_metric="accuracy")
    with pytest.raises(ValueError, match="no 'bald' configurations"):
        summarize(base, tmp_path / "s", plots=False, select_method="bald", select_metric="accuracy")
    with pytest.raises(ValueError, match="--select and --by"):
        summarize(base, tmp_path / "s", select_method="max_herding")


def test_output_inside_repository_is_refused(base):
    repo_root = Path(__file__).resolve().parents[2]
    with pytest.raises(ValueError, match="outside the repository"):
        summarize(base, repo_root / "summary-test-output")
