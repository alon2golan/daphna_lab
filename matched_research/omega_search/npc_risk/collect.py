"""Emit only matched, verified rows, including all/kept 1NN and Framework 2 readouts."""
import csv
import json
from pathlib import Path
import sys

root=Path("/cs/labs/daphna/tomn/projects")
ref=root/"cifar100_published_controls_45k_20261129/runs"
trials=root/"cifar100_npc_bootstrap_weight_45k_20261129"
fields=("one_nn_all","one_nn_kept","released_linear")
out=csv.writer(sys.stdout)
out.writerow(("condition","budget","mode","readout","npc","candidate","delta_pp"))
for condition in ("cifar100n","sym50"):
    for path in sorted((ref/condition/"npc/fits").glob("*/paired_metrics.json")):
        original=json.loads(path.read_text())
        for mode in ("risk_only","additive"):
            file=trials/mode/"runs"/condition/"npc/fits"/path.parent.name/path.name
            if not file.exists():
                continue
            result=json.loads(file.read_text())
            for k in ("condition","seed","budget","test_count","eligible_sha256","annotation_sha256"):
                assert result[k]==original[k]
            for k in fields:
                out.writerow((condition,result["budget"],mode,k,original[k],result[k],result[k]-original[k]))
