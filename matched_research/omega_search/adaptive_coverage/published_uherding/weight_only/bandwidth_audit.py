"""Compare actual source min-distance scalars on two devices and direct Euclidean distances."""
import numpy as np
import torch

from intervention import SUPPORT, UNIT
from study import ROOT, archive, load, order_dir, release, write_table


def main():
    _,arrays,eligible,_=load()
    raw=np.asarray(arrays["train.features"][eligible])
    x=raw/np.linalg.norm(raw,axis=-1,keepdims=True)
    base,_=release.released_selector(raw)
    norm=base.__init__.__globals__["compute_norm"]
    rows=[]
    for m in (SUPPORT,UNIT):
        for b in range(200,2001,100):
            h=archive(order_dir(m,"clean")/f"query_{b:04d}/history.npz")
            bought=torch.from_numpy(x[h["previous"]])
            d=torch.tril(norm(bought,bought,"cuda",batch_size=512),diagonal=-1)
            actual=float(d[d>0].min().item())
            exact_pairs=torch.pdist(bought.to(device="cuda",dtype=torch.float64))
            exact=float(exact_pairs[exact_pairs>0].min().item())
            anchor=float(h["bandwidth"])
            rows.append(dict(method=m,budget=b,device=torch.cuda.get_device_name(),purchased=len(bought),
                             original_a5000_float32=anchor,observed_comparison_float32=actual,
                             direct_float64=exact,exact_float32_match=actual==anchor))
    write_table(ROOT/"bandwidth_audit.csv",rows)


if __name__=="__main__":
    main()
