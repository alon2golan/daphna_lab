"""Reopen each pinned source bank and publish the clean test truth used to independently recount predictions."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'prototype_maxherding_20261211'))
from maxhead import native_archive, t


def run():
    t.CASES=('clean','sym20','sym30','sym40','sym50','asym20','asym30','asym40','asym50','cifar100n')
    for bank in ('simclr','byol','imagenet50'):
        _,_,samples,_,_,_,_=native_archive(bank)
        truth=samples['official_test'][1]
        dest=ROOT/bank
        dest.mkdir(exist_ok=True)
        np.save(dest/'official_test_truth.npy',truth)
        path=dest/'truth-seal.json'
        path.write_text(json.dumps(dict(test_count=len(truth),test_labels_hash=hashlib.sha256(np.ascontiguousarray(truth).view(np.uint8)).hexdigest()),indent=2)+'\n')


if __name__=='__main__':
    run()
