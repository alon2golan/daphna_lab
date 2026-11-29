"""Compare uncertainty rankings on identical, still-unqueried MaxHerding pools."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import softmax, xlogy
from sklearn.metrics import roc_auc_score
import torch

from deep_al.vast_noisy.herding_js_followup20261120 import core, worker
from deep_al.vast_noisy.herding20261119 import evaluate
from deep_al.vast_noisy.submission20261019 import adapters

PROJECTS = Path("/cs/labs/daphna/tomn/projects")
STOCK = PROJECTS / "cifar100_herding_20261119/study"
HUMAN = PROJECTS / "cifar100n_expansion_20261129/herding/reference"
CONDITIONS = ["clean", "sym20", "sym30", "sym50", "asym20", "asym30", "asym50", "cifar100n"]
BUDGETS = (400, 800, 1200, 1600, 2000)


def entropy(p):
    return -xlogy(p, p).sum(axis=1)


def margin(p, winners):
    rivals = p.copy()
    rivals[np.arange(len(p)), winners] = -np.inf
    return p[np.arange(len(p)), winners] - rivals.max(axis=1)


def statistics(scores, errors):
    # At tied scores on the top-10% boundary, average over all tied selections.
    k = int(np.ceil(len(scores) / 10))
    boundary = np.partition(scores, len(scores) - k)[-k]
    above, tied = scores > boundary, scores == boundary
    risk = (errors[above].sum() + (k - above.sum()) * errors[tied].mean()) / k
    return dict(auroc=roc_auc_score(errors, scores) if np.unique(errors).size == 2 else np.nan,
                top_decile_error=risk, pool_error=errors.mean(), count=len(errors))


def load_pool(condition):
    followup = PROJECTS / "cifar100_js_followup_20261120/study"
    plan = worker.reference.checked_plan(followup)
    if Path(plan["reference_root"]) != STOCK or (followup / "inputs").resolve() != STOCK / "inputs":
        raise ValueError("Unexpected reference acquisition study")
    arrays, pool, _ = worker.reference.load_data(followup, plan)
    graph = worker.geometry.load(plan["geometry"], "teacher")
    acquired = pd.read_csv(STOCK / "trajectories/clean_maxherding/acquisitions.csv")
    provenance = json.loads((STOCK / "inputs/provenance.json").read_text())
    for key in ("train.labels", "test.labels"):
        path = Path(provenance["files"][key])
        if adapters.manifests.file_hash(path) != provenance["sha256"][key]:
            raise ValueError(f"Changed label order for {key}")
        arrays[key] = np.load(path)
    clean = np.asarray(arrays["train.labels"])[pool]
    noise_path = (PROJECTS / "cifar100n_expansion_20261129/inputs/human.npy" if condition == "cifar100n"
                  else Path(plan["noises"][condition]["observed_path"]))
    if condition != "cifar100n" and adapters.manifests.file_hash(noise_path) != plan["noises"][condition]["observed_sha256"]:
        raise ValueError("The archived annotation pool has changed")
    if condition == "cifar100n":
        approved = json.loads((noise_path.parent / "manifest.json").read_text())
        if adapters.manifests.file_hash(noise_path) != approved["human_sha256"]:
            raise ValueError("The human annotation file has changed")
        np.testing.assert_array_equal(np.load(noise_path.parent / "clean.npy"), arrays["train.labels"])
    observed = np.load(noise_path)[pool]
    indices = np.full(len(arrays["train.labels"]), -1)
    indices[pool] = np.arange(len(pool))
    history = indices[acquired.row_index.to_numpy()]
    if history.min() < 0 or len(np.unique(history)) != 2000:
        raise ValueError("Invalid MaxHerding order")
    z = adapters.unit_features(arrays["train.features"][pool])
    return arrays, pool, graph, observed, clean, history, z


def run(condition, output, observer=None):
    arrays, pool, graph, observed, clean, history, z = load_pool(condition)
    rows = []
    for b in BUDGETS:
        ids = history[:b]
        hard = core.propagate(graph, ids, observed[ids], 100, 3, "observed")[0]
        soft = core.propagate(graph, ids, observed[ids], 100, 3, "soft")[0]
        mean = (hard + soft) / 2
        cls = mean.argmax(axis=1)
        scores = dict(broadcast_js=core.pairwise_js(hard, soft), entropy=entropy(mean),
                      midpoint_margin=(1-margin(mean, cls))/2,
                      robust_margin=(1-np.minimum(margin(hard, cls), margin(soft, cls)))/2)
        errors = dict(graph_error=cls != clean, annotation_error=observed != clean)
        prediction, _ = evaluate.one_nn(z[ids], observed[ids], z, device="cpu")
        errors["nn_error"] = prediction != clean
        archive = HUMAN if condition == "cifar100n" else STOCK
        folder = archive / "trajectories" / (condition+"_maxherding")
        metrics = folder / f"budget_{b:04d}/metrics.json"
        if metrics.exists():
            acq = pd.read_csv(folder / "acquisitions.csv").iloc[:b]
            np.testing.assert_array_equal(acq.row_index, pool[ids])
            np.testing.assert_array_equal(acq.observed_annotation, observed[ids])
            record = json.loads(metrics.read_text())
            state = torch.load(record["classifier_checkpoint"], map_location="cpu", weights_only=True)
            model = adapters.model.MLPClassifierTorch(z.shape[1], 256, 100)
            model.load_state_dict(state["state_dict"])
            test_logits = evaluate.logits(model, adapters.unit_features(arrays["test.features"]), device="cpu")
            acc = 100*np.mean(test_logits.argmax(axis=1)==arrays["test.labels"])
            if abs(acc-record["classifier_accuracy_percent"]) > .021:
                raise ValueError(f"Classifier replay differs: {acc} vs {record['classifier_accuracy_percent']}")
            p = softmax(evaluate.logits(model, z, device="cpu"), axis=1)
            scores["mlp_margin"] = 1-margin(p, p.argmax(axis=1))
            errors["mlp_error"] = p.argmax(axis=1) != clean
        mask = np.ones(len(pool), dtype=bool)
        mask[ids] = False
        if observer is not None:
            observer(condition, b, ids, scores, z, observed,
                     arrays["test.features"], arrays["test.labels"], history)
        for score, values in scores.items():
            for target, err in errors.items():
                rows.append(dict(condition=condition,budget=b,score=score,target=target,
                                 **statistics(values[mask],err[mask])))
        print(f"Verified {condition} {b}", flush=True)
    pd.DataFrame(rows).to_csv(output,index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("task",type=int)
    parser.add_argument("output",type=Path)
    args = parser.parse_args()
    run(CONDITIONS[args.task],args.output)
