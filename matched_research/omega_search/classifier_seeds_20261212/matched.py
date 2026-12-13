"""Require an exact same-runtime preprocessing control. Never substitute an archive score."""
from pathlib import Path
import sys
import hashlib
import numpy as np

from canonical import Canonical
from repeat import CASES, PRIMARY, SCREEN, read, original, Replay


def main(idx, stage):
    bank,case=CASES[idx]
    assert bank!="imagenet50"
    repro=Canonical(bank,case)
    # Separate scratch caches and submission receipts for contemporary controls.
    repro.base=repro.base.parent/"matched"
    repro.base.mkdir(exist_ok=True)
    simple=Replay(bank,case)
    simple.base=simple.base/"verification"
    simple.base.mkdir(exist_ok=True)
    methods=PRIMARY[bank] if stage=="primary" else ["probcover","cross_pc"]
    orders={m:read(bank,case,m,repro.eligible,repro.obs,repro.pin) for m in methods}
    rows=[]
    for seed in (0,1,2):
        for b in SCREEN:
            common=None
            for method in methods:
                x,y,cert=orders[method]
                key=original.membership(x[:b],y[:b])
                assert key==cert[b]["membership_key"]
                pred=repro.predict(x[:b],y[:b],seed)
                if b==100:
                    if common is None:common=pred
                    np.testing.assert_array_equal(pred,common)
                verify=seed==0 and b in (100,400)
                if verify:
                    alternate=simple.predict(x[:b],y[:b],seed)
                    np.testing.assert_array_equal(pred,alternate)
                score=float(100*np.mean(pred==repro.truth))
                rows.append(dict(bank=bank,condition=case,method=method,budget=b,eval_seed=seed,
                    acquisition_seed=0,annotation_sha256=repro.pin,membership_key=key,
                    test_count=len(pred),mlp=score,archive_seed_zero=float(cert[b]["mlp"]),
                    verified_with_second_path=int(verify),
                    prediction_sha256=hashlib.sha256(pred.astype("<i8").tobytes()).hexdigest()))
                original.write_csv(repro.base/(stage+".csv"),rows)
                print(bank,case,stage,method,b,seed,score,verify,flush=True)


if __name__=="__main__":main(int(sys.argv[1]),sys.argv[2])
