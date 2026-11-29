"""Export completed reference checkpoints and exact RNG states for independent CPU forks."""
import json
from pathlib import Path
import numpy as np
import torch

root=Path("/cs/labs/daphna/tomn/projects/cifar100_published_controls_45k_20261129")
rows=[]
for cond in ("cifar100n","sym50"):
    folder=root/"runs"/cond/"npc/fits"
    for budget in (400,800,1200,1600,2000):
        before=folder/f"{budget-100:05d}"
        final=folder/f"{budget:05d}"
        if not (final/"paired_metrics.json").exists():
            continue
        with np.load(before/"global_history.npz") as src:
            h={k:src[k].tolist() for k in src}
        h["state"]=torch.load(before/"fit_state.pt",map_location="cpu",weights_only=True)["rng"]["numpy"]
        with np.load(final/"global_history.npz") as dest:
            h["next"]=dest["global_rows"][-100:].tolist()
        h["reference_accuracy"]=json.loads((final/"paired_metrics.json").read_text())["one_nn_all"]
        h["condition"],h["budget"]=cond,budget
        rows.append(h)
print(json.dumps(rows))
