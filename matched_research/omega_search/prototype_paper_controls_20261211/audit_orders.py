"""Validate every transferred published U order and its recorded acquired observations."""
import json
from pathlib import Path
import numpy as np
import transfer

ROOT=Path(__file__).resolve().parent
out=[]
for bank in ("simclr","imagenet50"):
    _,_,_,eligible,ann,observed,_=transfer.archive(bank)
    first=None
    for condition in ann:
        f=ROOT/bank/"orders"/condition/"released_uherding.npz"
        with np.load(f) as order:
            local=order["local"]
            assert len(np.unique(local))==len(local)==1400
            np.testing.assert_array_equal(order["rows"],eligible[local])
            np.testing.assert_array_equal(order["known"],observed[condition][local])
            if first is None:first=local[:100].copy()
            np.testing.assert_array_equal(first,local[:100])
            hashes=[]
            for b in range(100,1401,100):
                if (bank,condition)==("imagenet50","clean"):
                    p=ROOT.parent/"released_u_imagenet_20261211/rounds"/f"{b:04d}"/"history.npz"
                    pick,answers="picked","answers"
                else:
                    p=ROOT/bank/"rounds"/condition/f"{b:04d}"/"history.npz"
                    pick,answers="q","y"
                with np.load(p) as h:
                    np.testing.assert_array_equal(h["previous"],local[:b-100])
                    np.testing.assert_array_equal(h[pick],local[b-100:b])
                    np.testing.assert_array_equal(h[answers],order["known"][b-100:b])
                hashes.append(transfer.sha(p))
            out.append(dict(bank=bank,condition=condition,eligible_count=len(eligible),annotation_sha256=ann[condition][1],order_sha256=transfer.sha(f),history_sha256=hashes))
(ROOT/"release_order_audit.json").write_text(json.dumps(out,indent=2)+"\n")
print(len(out),"complete release orders, 154 paired rounds")
