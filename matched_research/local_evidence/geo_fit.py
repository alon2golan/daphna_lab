"""Replay the released classifier, changing only its feature transform."""
import argparse
import json
from pathlib import Path

import numpy as np
import run_official as npc
from fresh import WRAPPER_SHA
from geometry import transform

GRAPH_SHA = "b76897f7fb38c60d56a9865ca7b3acd8aba7d7aa4af0e9eb4e336b29fda7b892"


def run(args):
    from yacs.config import CfgNode
    work, official, runs, graph = [p.resolve() for p in (args.work, args.official, args.runs, args.graph)]
    condition, seed = npc.CONDITIONS[args.task % 7], args.first_seed + args.task // 7
    name = f"{condition}_s{seed}"
    archive = runs / name
    summary = json.loads((archive / "summary.json").read_text())
    provenance = json.loads((archive / "provenance.json").read_text())
    if ((summary["condition"], summary["seed"], summary["smoke"]) != (condition, seed, False)
            or provenance["upstream_source_sha256"] != npc.UPSTREAM_SOURCE_SHA256
            or provenance["wrapper_sha256"] != WRAPPER_SHA
            or npc.file_sha256(Path(npc.__file__)) != WRAPPER_SHA
            or npc.file_sha256(graph) != GRAPH_SHA
            or tuple(c["budget"] for c in summary["cells"]) != npc.BUDGETS):
        raise ValueError("Unexpected source or archived run")
    out = work / "fits_geo" / name
    out.mkdir(parents=True, exist_ok=True)
    inputs = official / "inputs"
    _, successor = npc.read_inputs(inputs)
    release, paths, _, _ = npc.load_upstream(official / f"active_learning_with_label_noise-{npc.UPSTREAM_COMMIT}")
    npc.configure_data(release, paths, inputs, successor, condition, seed)
    x, t = [np.load(inputs / f"{k}_features.npy") for k in ("train", "test")]
    with np.load(graph, allow_pickle=False) as saved:
        neighbors = saved["neighbors"]
    banks = {"identity": (x, t), "global": transform(x, t), "local": transform(x, t, neighbors)}
    for base in summary["cells"]:
        budget = base["budget"]
        snapshot = archive / "fits" / f"{budget:05d}"
        result = out / f"{budget:05d}.json"
        if result.exists():
            raise FileExistsError(result)
        with (snapshot / "fit_cfg.yaml").open() as stream:
            cfg = release.cfg
            cfg.clear()
            cfg.update(CfgNode.load_cfg(stream))
        cfg.DATASET.ROOT_DIR = str(inputs)
        cfg.OUT_DIR = cfg.EXP_DIR = cfg.EPISODE_DIR = str(out)
        release.lu.setup_logging(cfg)
        data = release.Data(cfg)
        datasets = tuple(data.getDataset(inputs, isTrain=is_train, only_features=True,
                                         representation_model="byol")[0] for is_train in (True, False))
        fit = snapshot / "fit_inputs.npz"
        if npc.file_sha256(fit) != base["fit_inputs_sha256"]:
            raise ValueError(f"Retained labels changed at {snapshot}")
        with np.load(fit, allow_pickle=False) as f:
            ids, keep = f["acquired_indices"], f["base_keep"]
            np.testing.assert_array_equal(datasets[0].noisy_labels[ids], f["observed_labels"])
        rows = {}
        for arm, (train, test) in banks.items():
            datasets[0].features, datasets[1].features = train, test
            state = release.torch.load(snapshot / "fit_state.pt", map_location="cpu", weights_only=True)
            row = npc.replay_fit(release, datasets, cfg, state, ids, keep)
            if arm == "identity" and any(row[k] != base[k] for k in ("accuracy", "prediction_sha256", "fitted_model_sha256", "kept")):
                raise ValueError(f"Identity replay diverged at {snapshot}")
            rows[arm] = row
        npc.write_json(result, dict(condition=condition, seed=seed, budget=budget, fit_sha=base["fit_inputs_sha256"],
                                    arms=rows, graph=GRAPH_SHA, wrapper=WRAPPER_SHA))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("work", "official", "runs", "graph"):
        p.add_argument(key, type=Path)
    p.add_argument("first_seed", type=int)
    p.add_argument("task", type=int)
    run(p.parse_args())
