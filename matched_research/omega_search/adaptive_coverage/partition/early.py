"""Export independently audited 1NN scores before the slower neural fits finish."""
import argparse
import csv
from pathlib import Path

import numpy as np

import run


def collect(static):
    if static:
        import static as ablation
        methods=(ablation.METHOD,)
    else:
        methods=run.METHODS
    root=run.ROOT
    plan=run.worker.checked_plan(root)
    eligible=np.load(root/'inputs/eligible.npy')
    output=[]
    for method in methods:
        reference_rows=None
        for c in run.CONDITIONS:
            rows,labels,records=run.heads.history(c,method,plan,eligible)
            if reference_rows is None:
                reference_rows=rows
            np.testing.assert_array_equal(reference_rows,rows)
            output.extend(records)
    with (root/'one_nn.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(output[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(output)
    print(len(output),'verified 1NN checkpoints')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--static',action='store_true')
    collect(p.parse_args().static)
