"""Score the archived 1NN predictions without changing acquisition or prediction."""
import argparse
import csv
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
from scipy.special import ndtr

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "weights"))
from pilot import auc, load_inputs
from weights import rank_probabilities


def retained_accuracy(uncertainty, wrong, fraction):
    count = int(round(len(wrong) * fraction))
    boundary = np.partition(uncertainty, count - 1)[count - 1]
    trusted = uncertainty < boundary
    tied = uncertainty == boundary
    mistakes = wrong[trusted].sum() + (count - trusted.sum()) * wrong[tied].mean()
    return 100 * (1 - mistakes / count)


def committee_scores(anchors, test, observations):
    similarity = test @ anchors.T
    gram = anchors @ anchors.T
    probabilities = rank_probabilities(len(anchors))
    relevant = np.flatnonzero(probabilities > 0)
    b = probabilities[relevant]
    scores = {condition: np.empty((len(test), 3)) for condition in observations}
    prediction = {condition: np.empty(len(test), dtype=int) for condition in observations}
    for start in range(0, len(test), 256):
        chunk = slice(start, start + 256)
        s = similarity[chunk]
        ranks = np.argsort(-s, axis=1, kind="stable")
        winner = ranks[:, :1]
        backups = ranks[:, relevant + 1]
        first = np.take_along_axis(s, winner, axis=1).astype(np.float64)
        other = np.take_along_axis(s, backups, axis=1).astype(np.float64)
        d1 = np.sqrt(np.maximum(0, 2 - 2*first))
        link_distance = np.sqrt(np.maximum(0, 2 - 2*gram[winner,backups].astype(np.float64)))
        scale = d1 * link_distance / np.sqrt(test.shape[1])
        # d_r²−d_1² = 2(first−other) for the unit-normalized embeddings.
        z = np.divide(first-other, scale, where=scale>0, out=np.full_like(other,np.inf))
        discounted = 2*ndtr(-z)*b
        for condition, y in observations.items():
            pred = y[winner]
            mismatch = y[backups] != pred
            scores[condition][chunk,0] = np.sum(discounted*mismatch,axis=1)
            scores[condition][chunk,1] = mismatch @ b
            scores[condition][chunk,2] = (y[ranks[:,:10]] != pred).mean(axis=1)
            prediction[condition][chunk] = pred[:,0]
    return scores, prediction


def run(args, history=None, fresh=None):
    manifest = json.loads((HERE.parents[1] / "human_grid/annotation_manifest.json").read_text())
    for name in ("clean","human"):
        if hashlib.sha256((args.human/f"{name}.npy").read_bytes()).hexdigest() != manifest[name + "_sha256"]:
            raise ValueError("Changed CIFAR-100N vectors")
    train,test,truth,labels = load_inputs(args.bank, args.archive, args.human)
    if fresh:
        labels = {**labels, **fresh(labels["clean"])}
    if history is None:
        history = np.load(args.archive / "trajectories/clean_maxherding/selected_indices.npy")
    anchors = train[history[:args.budget]]
    obs = {c:y[history[:args.budget]] for c,y in labels.items()}
    source = args.archive / "trustscore.py"
    if hashlib.sha256(source.read_bytes()).hexdigest() != "650f73678d3d80370adb54def2091ccbf4a84d76d13d0713334348e7a91c9e86":
        raise ValueError("Unexpected Trust Score release")
    spec = importlib.util.spec_from_file_location("trust_release",source)
    release = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(release)
    scores,predictions = committee_scores(anchors,test,obs)
    with args.output.open("x",newline="",buffering=1) as fp:
        writer = csv.writer(fp)
        writer.writerow(("budget","condition","score","test_count","one_nn","auroc","accuracy90","accuracy80"))
        for condition,y in obs.items():
            wrong = predictions[condition] != truth
            names = ("geom","bootstrap","knn10")
            all_scores = dict(zip(names,scores[condition].T))
            if np.bincount(y,minlength=100).min() >= 2:
                model = release.TrustScore()
                model.fit(anchors,y)
                all_scores["trust"] = -model.get_score(test,predictions[condition]).astype(float)
            for name,v in all_scores.items():
                if not np.isfinite(v).all():
                    raise ValueError(f"Invalid {name} scores")
                writer.writerow((args.budget,condition,name,len(wrong),100*(1-wrong.mean()),auc(v,wrong),
                                 retained_accuracy(v,wrong,.9),retained_accuracy(v,wrong,.8)))
            print(args.budget,condition,flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("bank","archive","human"):
        p.add_argument(name,type=Path)
    p.add_argument("budget",type=int,choices=(400,800,1200,1600,2000))
    p.add_argument("output",type=Path)
    run(p.parse_args())
