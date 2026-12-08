"""Run the released ImageNet50 NPC selector and classifier with shared BYOL features."""
import argparse
import json
from pathlib import Path

import numpy as np
import run_official as ref

P = Path("/cs/labs/daphna/tomn/projects")
ROOT = P / "imagenet50_covsplit_20261208"
INPUT = ROOT / "inputs"
BANK = INPUT / "bank"
VIEW = ROOT / "npc_reference/inputs"
UPSTREAM = P / ("cifar_matched_npc_20261127/active_learning_with_label_noise-" + ref.UPSTREAM_COMMIT)
CONDITIONS = ("clean", "sym20", "sym30", "sym40", "sym50", "asym20", "asym30", "asym40", "asym50")
TASKS = [(c,m) for c in CONDITIONS for m in ("npc", "weighted_npc")]
BUDGETS = tuple(range(100, 2001, 100))


def prepare():
    VIEW.mkdir(exist_ok=True, parents=True)
    eligible = np.load(INPUT / "eligible.npy")
    for split in ("train","test"):
        x = np.load(BANK / f"{split}_features.npy", mmap_mode="r")
        y = np.load(BANK / f"{split}_targets.npy")
        assert x.shape == (len(y), 2048) and set(y) == set(range(50))
        for field, arr in (("features", x), ("targets",y)):
            dest = VIEW / f"{split}_{field}.npy"
            if split == "train":
                np.save(dest, arr[eligible])
            elif not dest.exists():
                dest.symlink_to(BANK / dest.name)
    np.testing.assert_array_equal(np.load(INPUT / "clean.npy"), np.load(BANK / "train_targets.npy"))
    assert len(eligible) == len(np.unique(eligible))
    ref.write_json(VIEW/"manifest.json",dict(eligible_sha256=ref.file_sha256(INPUT/"eligible.npy"),
        classes=json.loads((BANK/"train_manifest.json").read_text())["classes"], width=2048,
        inputs_sha256={p.name:ref.file_sha256(p) for p in VIEW.glob("*.npy")},
        annotation_sha256={c:ref.file_sha256(INPUT/f"{c}.npy") for c in CONDITIONS}))


def run(index):
    cond, arm = TASKS[index]
    meta = json.loads((VIEW/"manifest.json").read_text())
    assert ref.file_sha256(INPUT/"eligible.npy") == meta["eligible_sha256"]
    assert ref.file_sha256(INPUT/f"{cond}.npy") == meta["annotation_sha256"][cond]
    eligible = np.load(INPUT / "eligible.npy")
    observed = np.load(INPUT / f"{cond}.npy")[eligible]
    assert set(observed) <= set(range(50))
    official, feature_paths, _, yaml = ref.load_upstream(UPSTREAM)
    stock_config = UPSTREAM / "deep-al/configs/imagenet50/al/RESNET18.yaml"
    assert ref.file_sha256(stock_config) == "3cea821ee7f5253cdca95ccf8eaa3beab52de63d679efde3897e5580354091e6"
    out = ROOT/"npc_reference"/cond/arm
    out.mkdir(exist_ok=True, parents=True)
    config = yaml.safe_load(stock_config.read_text())
    assert config["MODEL"]["NUM_CLASSES"] == 50
    config["DATASET"].update(REPRESENTATION_MODEL="byol", REPRESENTATION_DIM=2048, ROOT_DIR=str(VIEW))
    kind, rate = ref.noise_spec(cond)
    config["NOISE"]["NOISE_TYPE"] = kind
    config["OUT_DIR"] = str(out)
    config_path = out/"byol.yaml"
    config_path.write_text(yaml.safe_dump(config))
    for split in ("train","test"):
        feature_paths[split]["IMAGENET50"]["byol"] = str(VIEW/f"{split}_features.npy")

    class Features(ref.FeatureDataset):
        def __init__(self, is_train):
            self.train = is_train
            split = "train" if is_train else "test"
            self.features = np.load(VIEW/f"{split}_features.npy")
            self.targets = np.load(VIEW/f"{split}_targets.npy")
            self.classes = list(range(50))
            self.only_features = True
            if is_train:
                self.noisy_labels = observed
                self.is_noisy = observed != self.targets
                self.noise_rate = rate

    class Data(official.Data):
        def getDataset(self, save_dir, isTrain=True, isDownload=False, only_features=False,
                       representation_model="simclr", exp_dir=None, project_features=False):
            assert only_features and representation_model == "byol" and not project_features
            ds = Features(isTrain)
            return ds, len(ds)

    official.Data = Data
    cli = ["--cfg", str(config_path), "--exp-name", "official", "--seed", "0", "--al", arm,
           "--initial_budget_size", "0", "--budget", "100", "--num_episodes", "20",
           "--distance_metric","l2", "--features_normalization","unit_norm", "--initial_delta","0.65",
           "--delta_policy","constant", "--lnl","aum", "--noise_type",kind, "--noise_rate",str(rate),
           "--noise_mom_coeff","0", "--use_linear_model", "--max_epoch","500"]
    ref.write_json(out/"config_record.json",dict(cli=cli, commit=ref.UPSTREAM_COMMIT, **meta))
    summaries = ref.install_snapshot_hooks(official, out, BUDGETS)
    ref.official_cli(official, cli)
    assert [r["budget"] for r in summaries] == list(BUDGETS)
    prev = np.empty(0,dtype=int)
    for b in BUDGETS:
        with np.load(out/"fits"/f"{b:05d}"/"fit_inputs.npz") as data:
            local, known = data["acquired_indices"], data["observed_labels"]
        assert local.shape == (b,) and len(np.unique(local)) == b and local.min() >= 0 and local.max() < len(eligible)
        np.testing.assert_array_equal(local[:-100], prev)
        np.testing.assert_array_equal(known, observed[local])
        prev = local.copy()
    dest = ROOT/"orders"/cond
    dest.mkdir(exist_ok=True, parents=True)
    tmp = dest/f"{arm}.pending.npz"
    np.savez(tmp, local=local, rows=eligible[local], known=known)
    tmp.replace(dest/f"{arm}.npz")
    ref.write_json(out/"summary.json",summaries)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action",choices=("prepare","run"))
    parser.add_argument("index",nargs="?",type=int)
    args = parser.parse_args()
    prepare() if args.action == "prepare" else run(args.index)
