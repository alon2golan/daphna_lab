"""Read archived orders/annotations and certify globally saturated first batches."""
import csv
import hashlib
from pathlib import Path
import sys
import numpy as np

root=Path("/cs/labs/daphna/tomn/projects/imagenet50_covsplit_20261208")
order=np.load(root/"orders/clean/maxherding.npz")
eligible=np.load(root/"inputs/eligible.npy")
rows=eligible[order["local"][:100]]
np.testing.assert_array_equal(rows,order["rows"][:100])
writer=csv.writer(sys.stdout,lineterminator="\n")
writer.writerow(("condition","classes","labels","max_equals_candidate_all_budgets","annotation_sha256"))
for case in ["clean",*[family+str(p) for family in ["sym","asym"] for p in (20,30,40,50)]]:
    path=root/"inputs"/(case+".npy")
    count=len(np.unique(np.load(path)[rows]))
    writer.writerow((case,count,100,count==50,hashlib.sha256(path.read_bytes()).hexdigest()))
