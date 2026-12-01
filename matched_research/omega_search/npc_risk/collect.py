"""Export verified paired metrics or integrity hashes for each arm's own ordered history."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

root = Path("/cs/labs/daphna/tomn/projects")
published = root / "cifar100_published_controls_45k_20261129"
trials = root / "cifar100_npc_bootstrap_weight_45k_20261129"
conditions = ("cifar100n", "sym50", "asym50", "sym30", "clean", "sym20", "asym20", "asym30", "sym40", "asym40")
fields = ("one_nn_all", "one_nn_kept", "released_linear")
arms = ("npc", "weighted_npc", "risk_only", "additive")


def verified_rows():
    eligible = np.load(published / "inputs/global_rows.npy")
    population = json.loads((published / "inputs/inputs.json").read_text())
    summaries = {}
    for condition in conditions:
        if condition not in population["annotations"]:
            continue
        observed = np.load(population["annotations"][condition]["full"])
        for arm in arms:
            checks = published/"runs"/condition/arm if arm in arms[:2] else trials/arm/"runs"/condition/"npc"
            history = np.empty(0, dtype=int)
            for file in sorted((checks/"fits").glob("*/paired_metrics.json")):
                result = json.loads(file.read_text())
                budget = result["budget"]
                assert result["condition"] == condition and result["seed"] == 0 and result["test_count"] == 10000
                assert result["eligible_sha256"] == population["eligible_sha256"]
                assert result["annotation_sha256"] == population["annotations"][condition]["full_sha256"]
                fit = file.parent/"fit_inputs.npz"
                metric = json.loads((file.parent/"baseline_result.json").read_text())
                fit_sha = hashlib.sha256(fit.read_bytes()).hexdigest()
                assert fit_sha == metric["fit_inputs_sha256"]
                out = file.parent/"global_history.npz"
                with np.load(fit) as f, np.load(out) as g:
                    rows = g["global_rows"]
                    assert len(rows) == budget and len(np.unique(rows)) == budget
                    np.testing.assert_array_equal(rows[:len(history)], history)
                    np.testing.assert_array_equal(rows, eligible[f["acquired_indices"]])
                    np.testing.assert_array_equal(g["observed_labels"], observed[rows])
                    np.testing.assert_array_equal(g["observed_labels"], f["observed_labels"])
                    np.testing.assert_array_equal(g["kept"], f["base_keep"])
                    assert g["kept"].dtype == bool and int(g["kept"].sum()) == result["kept"]
                    history = rows.copy()
                summaries[condition,budget,arm] = (result, fit_sha, hashlib.sha256(out.read_bytes()).hexdigest())
    return summaries


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--table", choices=("paired","controls","histories"), default="paired")
    table = p.parse_args().table
    summaries = verified_rows()
    out = csv.writer(sys.stdout, lineterminator="\n")
    if table == "histories":
        out.writerow(("condition","budget","arm","fit_inputs_sha256","global_history_sha256"))
        for key, (_, fit, history) in summaries.items():
            out.writerow((*key, fit, history))
    else:
        out.writerow(("condition","budget","mode","readout","npc","candidate","delta_pp") if table=="paired"
                     else ("condition","budget","mode","readout","reference","reference_accuracy","candidate","delta_pp"))
        for (condition, budget, arm), (result, _, _) in summaries.items():
            if arm not in arms[2:]:
                continue
            references = ("npc",) if table == "paired" else (("weighted_npc","additive") if arm=="risk_only" else ("weighted_npc",))
            for ref in references:
                original = summaries.get((condition,budget,ref))
                if original is None:
                    continue
                for k in fields:
                    ref_score = original[0][k]
                    which = () if table == "paired" else (ref,)
                    out.writerow((condition,budget,arm,k,*which,ref_score,result[k],result[k]-ref_score))
