"""Verify MaxHerding replay and compare at matched budgets and label hashes."""
from pathlib import Path
import hashlib
import json
import sys

import numpy as np
import pandas as pd

from search import HERE, LIB, METHODS
sys.path.insert(0, str(LIB))
from paired_acquisition_scores import KEY, compare, summarize, write


def collect():
    tables, overlaps = [], []
    for bank in ("simclr","byol","imagenet50"):
        folder = HERE/bank
        if not (folder/"candidate_nn.csv").is_file():
            continue
        meta = json.loads((folder/"order_audit.json").read_text())
        rows = pd.read_csv(folder/"candidate_nn.csv")
        assert set(rows.method) == set(METHODS) and rows.seed.eq(0).all() and rows.bank.eq(bank).all()
        assert rows.test_count.eq(2500 if bank=="imagenet50" else 10000).all()
        conditions = {"clean", *(f"{t}{r}" for t in ("sym","asym") for r in (20,30,40,50))}
        if bank != "imagenet50":
            conditions.add("cifar100n")
        assert set(rows.condition) == conditions and len(rows)==14*len(conditions)*len(METHODS)
        assert all(sorted(x)==list(range(100,1401,100)) for x in rows.groupby(["method","condition"]).budget.agg(list))
        def order(arm):
            info = meta["arms"][arm]
            assert info["unit_replay"] == 1400
            with np.load(folder/"orders"/(arm+".npz")) as bundle:
                history = bundle["rows"].astype("<i8")
            assert hashlib.sha256(history.tobytes()).hexdigest() == info["order_sha256"]
            assert len(history)==len(set(history))==1400
            return history
        for method in METHODS:
            parent = order("unit_max")
            candidate = order(method)
            for b in range(100,1401,100):
                diff = len(set(candidate[:b])-set(parent[:b]))
                assert diff==meta["arms"][method]["trace"][b//100-1]["different"]
                overlaps.append(dict(bank=bank,method=method,budget=b,different=diff))
        native = list((folder/"native").glob("*.csv"))
        if native:
            fits = pd.concat([pd.read_csv(p) for p in native])
            key = KEY + ["method","membership_key","test_count"]
            rows = rows.merge(fits[key+["mlp"]], how="left", on=key, validate="one_to_one")
            assert rows.mlp.count()==len(fits) and fits.mlp.between(0,100).all()
        else:
            rows["mlp"] = np.nan
        tables.append(rows)
    if not tables:
        print("Awaiting completed acquisition orders.")
        return
    data = pd.concat(tables,ignore_index=True)
    controls = pd.read_csv(LIB/"graph_variance_weight_20261211/accuracy.csv")
    contrast = {"neighbor_signal":["neighbor_global","self_signal"]}
    pairs = compare(data, controls, METHODS, contrast)
    panel = pairs[pairs.reference.isin(["best_three","pc_calibrated"])]
    key=KEY+["candidate","metric"]
    complete=panel.loc[panel.groupby(key).reference.transform("nunique")==2]
    best=complete.loc[complete.groupby(key).reference_accuracy.idxmax()].assign(reference="best_four")
    pairs=pd.concat([pairs,best],ignore_index=True)
    screen=pairs.query("reference=='best_four' and metric=='mlp' and budget in [100,400,800,1400]")
    gates=screen.groupby(["bank","candidate","condition"]).delta_pp.agg(cells="size", wins=lambda x:(x>0).sum(), mean_pp="mean").reset_index()
    gates["screen_pass"]=(gates.cells==4)&(gates.wins>=3)&(gates.mean_pp>=.5)
    for f, content in [("accuracy",data),("paired",pairs),("summary",summarize(pairs)),
                       ("overlap",pd.DataFrame(overlaps)),("gate",gates)]:
        write(content,HERE/(f+".csv"))
    print(gates[gates.screen_pass].to_string(index=False))


if __name__=="__main__":
    collect()
