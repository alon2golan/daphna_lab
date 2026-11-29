"""Replay the released NPC filter and classifier after two matched audit policies."""

import argparse
import importlib.metadata
import json
from pathlib import Path

import numpy as np

import active_audit as graph_audit
import run_official as npc


SEEDS = (74, 75, 76)
CASES = tuple((condition, seed) for seed in SEEDS for condition in npc.CONDITIONS)
POLICIES = ("aum", "signed")
GRAPH_SHA = "b76897f7fb38c60d56a9865ca7b3acd8aba7d7aa4af0e9eb4e336b29fda7b892"
GRAPH_CODE_SHA = "72df76b08512438890caa902f8df8f81f0c9f61fe6b5e652833e9b401c10337d"


def read(path):
    return json.loads(path.read_text())


def request_lists(walks, acquired, observed, aum, unqueried):
    count = len(acquired) // 10
    eyes = np.eye(100, dtype=np.float32)
    votes = walks[unqueried, :len(acquired)].astype(np.float32)
    local = walks[acquired, :len(acquired)]
    suspicion, rival = graph_audit.leave_one_out(local, observed, eyes)
    utility = graph_audit.signed_peer_utility(votes, votes @ eyes[observed], observed, rival, suspicion)
    aum_order = np.argsort(aum, kind="stable")
    signed_order = np.lexsort((np.arange(len(acquired)), -suspicion, -utility))
    return {"aum": aum_order[:count], "signed": signed_order[:count]}


def apply_answers(observed, request, answers):
    edited = observed.copy()
    edited[request] = answers
    return edited


def check_reference(run, official, condition, seed):
    saved = read(run / "provenance.json")
    summary = read(run / "summary.json")
    flags = dict(zip(saved["official_cli"][:-1], saved["official_cli"][1:]))
    expected = {"--al": "npc", "--initial_budget_size": "0", "--budget": "100", "--num_episodes": "20",
                "--initial_delta": "0.65", "--delta_policy": "constant", "--distance_metric": "l2",
                "--features_normalization": "unit_norm", "--lnl": "aum", "--noise_mom_coeff": "0",
                "--max_epoch": "500", "--seed": str(seed)}
    if (any((row["condition"], row["seed"], row["smoke"]) != (condition, seed, False) for row in (saved, summary))
            or saved["input_manifest"]["bank_sha256"] != npc.BANK_HASHES
            or saved["upstream_commit"] != npc.UPSTREAM_COMMIT
            or saved["upstream_source_sha256"] != npc.UPSTREAM_SOURCE_SHA256
            or saved["wrapper_sha256"] != npc.file_sha256(Path(npc.__file__))
            or saved["gpu"] != official.torch.cuda.get_device_name()
            or any(importlib.metadata.version(name) != version for name, version in saved["packages"].items())
            or any(flags.get(key) != value for key, value in expected.items())
            or "--use_linear_model" not in saved["official_cli"]
            or "--use_noise_dropout" in saved["official_cli"]
            or "--train_on_all_labeled_data" in saved["official_cli"]
            or tuple(row["budget"] for row in summary["cells"]) != npc.BUDGETS):
        raise ValueError(f"Run or runtime differs from the released NPC reference: {run}")
    return summary


def replay(args):
    condition, seed = CASES[args.task]
    run = args.archive / "runs" / f"{condition}_s{seed}"
    inputs = args.official / "inputs"
    upstream = args.official / f"active_learning_with_label_noise-{npc.UPSTREAM_COMMIT}"
    meta, successor = npc.read_inputs(inputs)
    official, features, _, _ = npc.load_upstream(upstream)
    npc.configure_data(official, features, inputs, successor, condition, seed)
    summary = check_reference(run, official, condition, seed)
    if meta != read(run / "provenance.json")["input_manifest"]:
        raise ValueError("Prepared NPC data differs from the archived run")
    if (npc.file_sha256(args.graph) != GRAPH_SHA
            or npc.file_sha256(Path(graph_audit.__file__)) != GRAPH_CODE_SHA):
        raise ValueError("Graph geometry or signed audit code changed")

    from yacs.config import CfgNode

    output = args.output / ("canary" if args.canary else f"{condition}_s{seed}")
    output.mkdir(parents=True)
    episodes = summary["cells"][:1] if args.canary else summary["cells"]
    last_budget = episodes[-1]["budget"]
    with np.load(run / "fits" / f"{last_budget:05d}" / "fit_inputs.npz", allow_pickle=False) as last:
        anchors = last["acquired_indices"]
    with np.load(args.graph, allow_pickle=False) as graph:
        neighbors = graph["neighbors"]
    if (anchors.shape != (last_budget,) or len(np.unique(anchors)) != last_budget
            or np.any((anchors < 0) | (anchors >= len(neighbors))) or neighbors.shape != (50000, 13)):
        raise ValueError("Invalid NPC acquisition order or neighbor count")
    # The audit selects queries from training data alone.
    walks, _ = graph_audit.path_counts(neighbors, np.empty((0, 13), dtype=np.int32), anchors, 3)
    records = []
    for base in episodes:
        budget = base["budget"]
        snapshot = run / "fits" / f"{budget:05d}"
        destination = output / f"{budget:05d}"
        destination.mkdir()
        source = snapshot / "fit_inputs.npz"
        if read(snapshot / "baseline_result.json") != base or npc.file_sha256(source) != base["fit_inputs_sha256"]:
            raise ValueError(f"Official inputs changed at {snapshot}")
        with np.load(source, allow_pickle=False) as payload:
            acquired, observed, scores, keep = (payload[key] for key in (
                "acquired_indices", "observed_labels", "aum_scores", "base_keep",
            ))
        np.testing.assert_array_equal(acquired, anchors[:budget])
        if observed.shape != (budget,) or not np.isfinite(scores).all() or int(keep.sum()) != base["kept"]:
            raise ValueError(f"Invalid archived budget inputs at {snapshot}")
        unqueried = np.setdiff1d(np.arange(len(neighbors)), acquired, assume_unique=True)
        requests = request_lists(walks, acquired, observed, scores, unqueried)
        if any(len(np.unique(rows)) != budget // 10 for rows in requests.values()):
            raise ValueError("Both audit arms require the exact same number of distinct rechecks")

        cfg = official.cfg
        with (snapshot / "fit_cfg.yaml").open() as stream:
            cfg.clear()
            cfg.update(CfgNode.load_cfg(stream))
        cfg.DATASET.ROOT_DIR = str(inputs)
        cfg.OUT_DIR = cfg.EXP_DIR = cfg.EPISODE_DIR = str(destination)
        official.lu.setup_logging(cfg)
        data = official.Data(cfg)
        datasets = tuple(data.getDataset(inputs, isTrain=is_train, only_features=True,
                                         representation_model="byol")[0] for is_train in (True, False))
        train, test = datasets
        np.testing.assert_array_equal(train.noisy_labels[acquired], observed)
        noise_flags = train.is_noisy[acquired].copy()
        state = official.torch.load(snapshot / "fit_state.pt", map_location="cpu", weights_only=True)
        if args.canary:
            identity = npc.replay_fit(official, datasets, cfg, state, acquired, keep)
            for key in ("kept", "accuracy", "prediction_sha256", "fitted_model_sha256"):
                if identity[key] != base[key]:
                    raise ValueError(f"Zero-recheck classifier replay diverged at {key}")
            npc.write_json(output / "identity.json", identity)

        row = dict(budget=budget, requests=budget // 10, official_pct=base["accuracy"],
                   fit_inputs_sha256=base["fit_inputs_sha256"],
                   fit_state_sha256=npc.file_sha256(snapshot / "fit_state.pt"),
                   overlap=int(len(np.intersect1d(*requests.values()))), arms={})
        proof = dict(acquired=acquired, observed=observed)
        for policy in POLICIES:
            selected = requests[policy]
            answers = train.targets[acquired[selected]]
            corrected = apply_answers(observed, selected, answers)
            train.noisy_labels[acquired] = corrected
            train.is_noisy[acquired] = noise_flags
            train.is_noisy[acquired[selected]] = False
            # Replay both fits from the archived states. Equal corrected labels give an identical fit.
            if policy == "signed" and np.array_equal(corrected, proof["aum_labels"]):
                retained, trained = proof["aum_keep"], row["arms"]["aum"]
            else:
                npc.restore_rng(official.torch, state["rng"])
                detector = official.LearningWithNoisyLabels(train, test, cfg)
                retained = detector.identify_noisy_samples(acquired, unqueried, return_scores=True)[0]
                del detector
                if retained.shape != (budget,) or retained.dtype != np.bool_ or not retained.any():
                    raise ValueError(f"Released LowBudgetAUM returned an invalid training mask: {policy}")
                trained = npc.replay_fit(official, datasets, cfg, state, acquired, retained)
            row["arms"][policy] = dict(trained, corrected=int((corrected != observed).sum()),
                                       rechecked_kept=int(retained[selected].sum()))
            proof.update({f"{policy}_requests": selected, f"{policy}_answers": answers,
                          f"{policy}_labels": corrected, f"{policy}_keep": retained})
        np.savez_compressed(destination / "audit_inputs.npz", **proof)
        row["audit_inputs_sha256"] = npc.file_sha256(destination / "audit_inputs.npz")
        records.append(row)
        npc.write_json(destination / "result.json", row)
        print(f"Completed {condition} seed {seed} B{budget}: {row['arms']['aum']['accuracy']:.2f}% "
              f"and {row['arms']['signed']['accuracy']:.2f}%", flush=True)

    npc.write_json(output / "summary.json", dict(condition=condition, seed=seed, rows=records,
                   source_sha256=npc.file_sha256(Path(__file__)), graph_sha256=GRAPH_SHA,
                   upstream_commit=npc.UPSTREAM_COMMIT, wrapper_sha256=npc.file_sha256(Path(npc.__file__)),
                   official_summary_sha256=npc.file_sha256(run / "summary.json")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", type=int, choices=range(len(CASES)))
    for field in ("official", "archive", "graph", "output"):
        parser.add_argument(field, type=lambda path: Path(path).resolve())
    parser.add_argument("--canary", action="store_true")
    replay(parser.parse_args())
