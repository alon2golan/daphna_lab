"""Command line entry point: python -m audio_embeddings.cli ..."""

from __future__ import annotations

import argparse
from pathlib import Path

from .extraction.extractor import extract, finalize_compact_extraction
from .data.compact_utils import pack_audio_batches
from .data.manifest import build_manifest
from .training.trainer_al import run_experiment


def _load_yaml(path: Path) -> dict:
    try:
        import yaml
    except ImportError as exc:
        raise RuntimeError("running configured experiments requires PyYAML; install audio_embeddings/requirements.txt") from exc
    path = path.expanduser().resolve()
    value = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError("configuration file must contain a YAML mapping")
    base_name = value.pop("base_config", None)
    if base_name is None:
        return value
    base_path = (path.parent / base_name).resolve()
    if path == base_path:
        raise ValueError("base_config cannot refer to the config itself")
    base = _load_yaml(base_path)

    def merge(left: dict, right: dict) -> dict:
        merged = dict(left)
        for key, item in right.items():
            if isinstance(item, dict) and isinstance(merged.get(key), dict):
                merged[key] = merge(merged[key], item)
            else:
                merged[key] = item
        return merged

    return merge(base, value)


def _preprocessing_from_config(path: Path | None) -> dict | None:
    """The ``preprocessing:`` block of a run-al YAML, so extraction matches the run."""
    if path is None:
        return None
    value = _load_yaml(path).get("preprocessing") or {}
    if not isinstance(value, dict):
        raise ValueError("preprocessing must be a mapping")
    return value


def main() -> None:
    parser = argparse.ArgumentParser(prog="audio-embeddings")
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("manifest", help="build a dataset JSONL manifest")
    build.add_argument("--dataset", required=True, choices=["fsd50k", "urbansound8k", "esc50", "as20k", "dcase", "dcase2016", "dcase-2016", "dcase2016_1", "dcase2016-1", "dcase20161", "dcase-2016-1", "dcase2016_4", "dcase2016-4", "dcase20164", "dcase-2016-4", "ks1", "ks2", "speech_commands_v1", "speech_commands_v2", "er", "iemocap"])
    build.add_argument("--root", type=Path, required=True, help="dataset files root")
    build.add_argument("--output", type=Path, required=True)
    build.add_argument("--metadata", type=Path, help="metadata directory/file (ER requires a CSV)")
    build.add_argument("--version")
    build.add_argument("--corpus", help="ER corpus name, such as IEMOCAP")
    build.add_argument("--seed", type=int, default=42)
    build.add_argument("--folds", type=int, default=5)

    run = commands.add_parser("extract", help="extract frozen embeddings")
    run.add_argument("--manifest", type=Path, required=True)
    run.add_argument("--model", choices=["beats", "clap", "panns", "ssast"], required=True)
    run.add_argument("--checkpoint", type=Path, required=True)
    run.add_argument("--output", type=Path, required=True, help="parent directory for immutable run output")
    run.add_argument("--batch-size", type=int, default=16)
    run.add_argument("--device", default="cpu", help="torch device, such as cpu or cuda:0")
    run.add_argument("--model-source", type=Path, help="official source directory; BEATs expects unilm/beats, SSAST expects ssast/src")
    run.add_argument("--checkpoint-metadata", type=Path, help="provenance JSON; required for SSAST")
    run.add_argument("--audio-index", type=Path, help="checksummed compact-audio index for one-shard extraction")
    run.add_argument("--archive-id", help="archive ID to extract when --audio-index is provided")
    run.add_argument("--temporary-root", type=Path, help="scratch directory for expanded audio")
    run.add_argument("--preprocessing-config", type=Path,
                     help="run-al YAML whose preprocessing: block configures extraction (window, SSAST frontend)")

    pack = commands.add_parser("pack-audio", help="package manifest audio into compressed batches")
    pack.add_argument("--manifest", type=Path, required=True)
    pack.add_argument("--output", type=Path, required=True)
    pack.add_argument("--batch-size", type=int, default=500)
    pack.add_argument("--max-uncompressed-bytes", type=int)

    finalize = commands.add_parser("finalize-extract", help="validate and combine compact-audio extraction shards")
    finalize.add_argument("--manifest", type=Path, required=True)
    finalize.add_argument("--audio-index", type=Path, required=True)
    finalize.add_argument("--output", type=Path, required=True, help="extraction output parent directory")

    extract_array = commands.add_parser("extract-array", help="generate or submit a SLURM extraction array")
    extract_array.add_argument("--manifest", type=Path, required=True)
    extract_array.add_argument("--audio-index", type=Path, required=True)
    extract_array.add_argument("--model", choices=["beats", "ssast"], required=True)
    extract_array.add_argument("--checkpoint", type=Path, required=True)
    extract_array.add_argument("--checkpoint-metadata", type=Path)
    extract_array.add_argument("--model-source", type=Path)
    extract_array.add_argument("--output", type=Path, required=True)
    extract_array.add_argument("--job-dir", type=Path, required=True)
    extract_array.add_argument("--batch-size", type=int, default=16)
    extract_array.add_argument("--device", default="cpu")
    extract_array.add_argument("--temporary-root", type=Path)
    extract_array.add_argument("--preprocessing-config", type=Path,
                               help="run-al YAML whose preprocessing: block each task passes to extract")
    extract_array.add_argument("--activate", type=Path)
    extract_array.add_argument("--working-directory", type=Path)
    extract_array.add_argument("--time", default="24:00:00")
    extract_array.add_argument("--mem", default="32G")
    extract_array.add_argument("--cpus-per-task", type=int, default=4)
    extract_array.add_argument("--partition")
    extract_array.add_argument("--gres", help="SLURM generic resources, for example gpu:1")
    extract_array.add_argument("--dependency")
    extract_array.add_argument("--submit", action="store_true")

    al = commands.add_parser("run-al", help="run a YAML-configured audio active-learning experiment")
    al.add_argument("--config", type=Path, required=True)
    al.add_argument("--device", help="override config device (cpu, cuda, or cuda:<index>)")

    sweep = commands.add_parser("sweep", help="dry-run or submit an independent SLURM job array")
    sweep.add_argument("--config", type=Path, required=True)
    sweep.add_argument("--job-dir", type=Path, required=True, help="external directory for generated sweep files")
    sweep.add_argument("--submit", action="store_true")
    sweep.add_argument("--dependency", help="SLURM dependency, for example afterok:12345")

    summary = commands.add_parser("summarize", help="cross-run learning-curve graphs for every run under a base directory")
    summary.add_argument("--base-dir", type=Path, required=True, help="directory holding <dataset>-<backbone>-<hash> run dirs")
    summary.add_argument("--label-setting", choices=["single", "multi"],
                         help="graph this label setting only (required when runs mix settings)")
    summary.add_argument("--metric", nargs="+", help="graph exactly these metrics (default: per label setting)")
    summary.add_argument("--output", type=Path, help="output directory (default: BASE_DIR/summary)")
    summary.add_argument("--recursive", action="store_true", help="find run dirs at any depth below --base-dir")
    summary.add_argument("--include-incomplete", action="store_true",
                         help="also graph runs without run.json (still running or crashed)")
    summary.add_argument("--top-k", type=int, metavar="K",
                         help="per figure, draw only the K best lines for its metric (mean over budgets) "
                              "plus every random line as the baseline")
    summary.add_argument("--select", metavar="METHOD",
                         help="copy the run dir(s) of METHOD's best configuration to <output>/<METHOD>_<METRIC>_best")
    summary.add_argument("--by", metavar="METRIC", help="metric that --select ranks configurations by (mean over budgets)")

    hps =commands.add_parser("select-hps", help="choose each method's setting on validation scores only")
    hps.add_argument("--base-dir", type=Path, required=True, help="directory holding <dataset>-<backbone>-<hash> run dirs")
    hps.add_argument("--metric", help="validation metric to select on (default: the dataset's first graphed metric, mAP)")
    hps.add_argument("--output", type=Path, help="output directory (default: BASE_DIR, so summarize draws the selection)")
    hps.add_argument("--label-setting", choices=["single", "multi"], help="use runs of this label setting only")
    hps.add_argument("--recursive", action="store_true", help="find run dirs at any depth below --base-dir")
    hps.add_argument("--include-incomplete", action="store_true", help="also use runs without run.json")

    source_ft = commands.add_parser("finetune-source",
                                    help="supervised fine-tuning on source datasets, excluding target audio")
    source_ft.add_argument("--config", type=Path, required=True)
    source_ft.add_argument("--device", help="override config device (cpu, cuda, or cuda:<index>)")

    args = parser.parse_args()
    if args.command == "manifest":
        count = build_manifest(args.dataset, args.root, args.output, version=args.version,
                               metadata=args.metadata, corpus=args.corpus, seed=args.seed, folds=args.folds)
        print(f"Wrote {count} samples to {args.output}")
    elif args.command == "extract":
        print(extract(args.manifest, args.model, args.checkpoint, args.output, batch_size=args.batch_size,
                      device=args.device, model_source=args.model_source,
                      checkpoint_metadata=args.checkpoint_metadata, audio_index=args.audio_index,
                      archive_id=args.archive_id, temporary_root=args.temporary_root,
                      preprocessing=_preprocessing_from_config(args.preprocessing_config)))
    elif args.command == "pack-audio":
        print(pack_audio_batches(args.manifest, args.output, batch_size=args.batch_size,
                                 max_uncompressed_bytes=args.max_uncompressed_bytes))
    elif args.command == "finalize-extract":
        print(finalize_compact_extraction(args.manifest, args.audio_index, args.output))
    elif args.command == "extract-array":
        from .extraction.slurm import build_extraction_array
        import subprocess
        archive_ids, script = build_extraction_array(
            args.manifest, args.audio_index, args.model, args.checkpoint, args.output, args.job_dir,
            batch_size=args.batch_size, device=args.device, checkpoint_metadata=args.checkpoint_metadata,
            model_source=args.model_source, temporary_root=args.temporary_root, dependency=args.dependency,
            activate=args.activate, working_directory=args.working_directory,
            time_limit=args.time, memory=args.mem, cpus=args.cpus_per_task,
            partition=args.partition, gres=args.gres, preprocessing_config=args.preprocessing_config)
        script_path = args.job_dir.expanduser().resolve() / "audio-extract-array.sh"
        script_path.write_text(script, encoding="utf-8", newline="\n")
        print(f"Prepared {len(archive_ids)} extraction tasks; script: {script_path}")
        if args.submit:
            result = subprocess.run(["sbatch", str(script_path)], capture_output=True, text=True, check=True)
            print(result.stdout.strip())
    elif args.command == "run-al":
        config = _load_yaml(args.config)
        if args.device is not None:
            config["device"] = args.device
        print(run_experiment(config))
    elif args.command == "summarize":
        from .evaluation.summarize import summarize
        print(summarize(args.base_dir, args.output, label_setting=args.label_setting, metrics=args.metric,
                        recursive=args.recursive, include_incomplete=args.include_incomplete,
                        top_k=args.top_k, select_method=args.select, select_metric=args.by))
    elif args.command == "finetune-source":
        from .training.finetune_source import finetune_source
        config = _load_yaml(args.config)
        if args.device is not None:
            config["device"] = args.device
        print(finetune_source(config))
    elif args.command == "select-hps":
        from .evaluation.select_hps import select_hps
        print(select_hps(args.base_dir, args.output, metric=args.metric, recursive=args.recursive,
                         include_incomplete=args.include_incomplete, label_setting=args.label_setting))
    else:
        from .sweep import build_sweep
        paths, script = build_sweep(args.config, args.job_dir, args.dependency)
        print(f"Planned {len(paths)} independent jobs:")
        for path in paths:
            print(f"  python -m audio_embeddings run-al --config {path}")
        print(script, end="")
        if args.submit:
            import subprocess
            script_path = args.job_dir.expanduser().resolve() / "audio-al-array.sh"
            script_path.write_text(script, encoding="utf-8", newline="\n")
            result = subprocess.run(["sbatch", str(script_path)], capture_output=True, text=True, check=True)
            print(result.stdout.strip())


if __name__ == "__main__":
    main()
