import json
from pathlib import Path
import sys
import numpy as np
from hierarchy import tree

HERE=Path(__file__).resolve().parent
PREV=HERE.parent/'graph_variance_weight_20261211'
sys.path.insert(0,str(PREV))
import order


def main(bank):
    provenance=order.load_source("covherding_balanced_coverage_20261211/geometry.py","pinned_data",
        "d9956ac65417a784f8fd72c1ab57b4a5fe3670fc99bbe6d184737e1fa4e0fd57")
    features,digest,ids_file,_,_,classes=provenance.source(bank)
    ids=np.load(ids_file); data=np.load(features,mmap_mode='r')
    graph,tally=tree(data[ids])
    folder=HERE/bank;folder.mkdir(exist_ok=True)
    dest=folder/'tree.npz'
    np.savez_compressed(folder/'tree.tmp.npz',**graph)
    (folder/'tree.tmp.npz').replace(dest)
    info=dict(bank=bank,features=digest,eligible_sha256=order.sha(ids_file),classes=classes,n=len(ids),
              splits=tally,tree_sha256=order.sha(dest))
    (folder/'tree.json').write_text(json.dumps(info,indent=2)+'\n')
    print(info,flush=True)


if __name__=='__main__': main(sys.argv[1])
