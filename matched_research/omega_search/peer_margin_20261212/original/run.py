"""Original three-bank acquisitions with common graph, margin classifier and all-label readouts."""
import argparse
import csv
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
P = Path("/cs/labs/daphna/tomn/projects")
PREVIOUS = P / "graph_variance_weight_20261211"
sys.path.insert(0, str(P / "prototype_maxherding_20261211"))
from maxhead import t, membership, write_csv
sys.path.insert(0, str(P / "prototype_diffusion_control_20261211"))
import diffusion
import grid
from native import worker
from split_selector import Continuation
from snapshot_io import use_copied_inputs

CASES = ("clean","sym20","sym30","sym40","sym50","asym20","asym30","asym40","asym50","cifar100n")
BUDGETS = tuple(range(100,1401,100))
ARMS = ("paired_u","peer_signed","peer_rescue")
DIFFUSION_SHA = "e2eeefe69a016971639c63205d8781ed3067b10980df70acf4b364f435869c74"


def journal(path, value):
    tmp = path.with_suffix(".pending")
    tmp.write_text(json.dumps(value, indent=2)+"\n")
    tmp.replace(path)


def prepare_graph(bank):
    assert t.sha(Path(diffusion.__file__)) == DIFFUSION_SHA
    _, src, view, ids, _, _, _ = t.archive(bank)
    feature_file = view / "train_features.npy"
    z = F.normalize(torch.tensor(np.asarray(np.load(feature_file, mmap_mode="r")), dtype=torch.float32,
                                 device="cuda"), dim=1)
    torch.backends.cuda.matmul.allow_tf32 = False
    matrix = diffusion.graph(*diffusion.neighbors(z,z,True))
    assert matrix.shape == (len(ids),len(ids)) and np.allclose(matrix.diagonal(),1)
    assert np.isfinite(matrix.data).all() and matrix.dtype == np.float32
    dest = ROOT / bank
    dest.mkdir(exist_ok=True)
    path=dest / "operator.npz"
    sp.save_npz(dest/"operator.pending.npz",matrix)
    (dest/"operator.pending.npz").replace(path)
    meta=t.read(PREVIOUS/bank/"evaluation_manifest.json")
    assert meta["eligible_sha256"] == t.sha(src/"inputs/eligible.npy")
    assert meta["feature_sha256"] == t.sha(feature_file)
    shutil.copyfile(PREVIOUS/bank/"evaluation_manifest.json", dest/"evaluation_manifest.json")
    journal(dest/"graph.json",dict(bank=bank, raw_feature_sha256=meta["feature_sha256"],
        eligible_sha256=meta["eligible_sha256"], diffusion_py=DIFFUSION_SHA,
        operator_sha256=t.sha(path),shape=list(matrix.shape),nnz=matrix.nnz))


def graph_teacher(matrix, ids, known):
    classes, inv, counts = np.unique(known, return_inverse=True, return_counts=True)
    rhs = torch.zeros((matrix.shape[0],len(classes)),device="cuda")
    rhs[torch.as_tensor(ids,device="cuda"),torch.as_tensor(inv,device="cuda")] = torch.as_tensor(
        1/counts[inv],dtype=torch.float32,device="cuda")
    with torch.inference_mode():
        propagated = diffusion.solve(matrix,rhs)
        mass = F.normalize(propagated.clamp_min(0),p=1,dim=1)
        assert torch.isfinite(mass).all()
        return classes[mass.argmax(1).cpu().numpy()]


def original_history(bank, case, src, eligible, obs, annotation_sha):
    if bank != "byol":
        path = src/"orders"/case/"uherding.npz"
        with np.load(path) as source:
            loc = source["local"][:1400].copy()
            np.testing.assert_array_equal(eligible[loc],source["rows"][:1400])
            np.testing.assert_array_equal(obs[loc],source["known"][:1400])
        cal = lambda b: path.parent/f"cal_{b:04d}"
    else:
        choices = [P/"cifar100_herding_20261119/study", P/"cifar100_grid_fill_20261201",
                   P/"cifar100n_expansion_20261129/herding/reference"]
        traj = next(base/"trajectories"/f"{case}_uherding" for base in choices if
                    (base/"trajectories"/f"{case}_uherding/inputs_1400/partitions/labeled_indices.npy").is_file())
        rows = np.load(traj/"inputs_1400/partitions/labeled_indices.npy")
        inverse = np.full(50000, -1, dtype=int)
        inverse[eligible] = np.arange(len(eligible))
        loc = inverse[rows]
        assert np.min(loc)>=0
        np.testing.assert_array_equal(eligible[loc],rows)
        cal = lambda b: traj/f"calibration_{b:04d}"
    assert len(np.unique(loc))==len(loc)==1400
    with (PREVIOUS/"archive_native.csv").open() as f:
        refs = {int(row["budget"]):row for row in csv.DictReader(f) if row["bank"]==bank and
                row["method"]=="uherding" and row["condition"]==case}
    assert set(refs) == set(BUDGETS)
    for b,row in refs.items():
        assert row["annotation_sha256"] == annotation_sha
        assert row["membership_key"] == membership(eligible[loc[:b]],obs[loc[:b]])
    return loc,cal


def student(raw, unit, ids, known, cfg, checkpoint):
    ev=worker.evaluate
    original=ev.study.margin_weights
    predictions=[]
    def capture(prob):
        predictions.append(np.argmax(prob,axis=1))
        return original(prob)
    ev.study.margin_weights=capture
    try:
        weight, info=ev.calibrated_margin(raw,unit,ids,known,cfg,checkpoint)
    finally:
        ev.study.margin_weights=original
    assert len(predictions)==1 and predictions[0].shape == weight.shape == (len(raw),)
    assert np.isfinite(weight).all() and np.all(weight>=-1e-6) and np.all(weight<=1.000001)
    return weight,predictions[0],float(info["temperature"])


def grid_evaluator():
    file=PREVIOUS/"evaluate.py"
    spec=importlib.util.spec_from_file_location("frozen_paired_native",file)
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.ROOT=ROOT
    mod.METHODS=ARMS
    return mod


def run(bank, case):
    assert t.sha(Path(diffusion.__file__))==DIFFUSION_SHA
    torch.backends.cuda.matmul.allow_tf32 = False
    folder = ROOT/bank
    a = t.read(folder/"graph.json")
    assert a["operator_sha256"]==t.sha(folder/"operator.npz")
    cpu=sp.load_npz(folder/"operator.npz")
    matrix = torch.sparse_csr_tensor(torch.tensor(cpu.indptr,dtype=torch.int32),torch.tensor(cpu.indices,dtype=torch.int32),
                                     torch.from_numpy(cpu.data),size=cpu.shape).cuda()
    _,src,view,eligible,ann,observed,truth=t.archive(bank)
    assert a["raw_feature_sha256"] == t.sha(view/"train_features.npy")
    assert a["eligible_sha256"] == t.sha(src/"inputs/eligible.npy")
    def new_oracle():
        return worker.AcquiredOracle(ann[case][0],eligible,ann[case][1])
    known_archive, calibrated=original_history(bank,case,src,eligible,observed[case],ann[case][1])
    raw=np.asarray(np.load(view/"train_features.npy",mmap_mode="r"))
    unit=worker.a.unit_features(raw)
    cache=P/"cifar100_broadcast_margin_20261129/sparse/cache" if bank=="byol" else src/"geometry/cache"
    if bank=="imagenet50":
        cfg=grid.config()
    else:
        use_copied_inputs(worker.evaluate.inputs)
        _, checked, cfg=worker.load_data(src,worker.checked_plan(src))
        np.testing.assert_array_equal(checked,eligible)
    assert cfg.OPTIM.MAX_EPOCH==300 and cfg.RNG_SEED==0
    first=np.load(cache/"first.npy")
    np.testing.assert_array_equal(first,known_archive[:100])
    dest=folder/"evaluation/orders"/case
    dest.mkdir(parents=True,exist_ok=True)
    nnrows=[]
    from exploratory_nn import neighbors
    test=np.load(view/"test_features.npy",mmap_mode="r")
    evaluator=grid_evaluator()
    for mode in ARMS:
        output=dest/(mode+".npz")
        trace_path=dest/(mode+".json")
        if not output.is_file():
            oracle=new_oracle()
            state=Continuation(cache)
            ids=first.copy()
            known=oracle.query(eligible[ids])
            trace=[]
            for b in range(100,1400,100):
                same=np.array_equal(ids,known_archive[:b])
                archived=calibrated(b)
                can_reuse=same and (archived/"best.pt").is_file() and (archived/"training_summary.json").is_file()
                # Per-job temporary storage keeps the archived source files read-only.
                with TemporaryDirectory() as tmp:
                    checkpoint=archived if can_reuse else Path(tmp)/"calibration"
                    weight,pred,temp=student(raw,unit,ids,known,cfg,checkpoint)
                if mode=="paired_u":
                    diff=None
                else:
                    peer=graph_teacher(matrix,ids,known)
                    disagree=pred!=peer
                    diff=float(disagree.mean())
                    weight=weight.copy()
                    weight[disagree]=2-weight[disagree] if mode=="peer_signed" else 1.
                added,_=state.query(weight)
                trace.append(dict(before=b,temperature=temp,used_archive=can_reuse,disagreement=diff,
                    matched_archive_prefix=same, original_next_batch_overlap=len(np.intersect1d(added,known_archive[b:b+100]))))
                ids=np.r_[ids,added]
                known=np.r_[known,oracle.query(eligible[added])]
                assert len(ids)==len(np.unique(ids))==b+100
            journal(trace_path,trace)
            worker.study.save_npz(output,local=ids,rows=eligible[ids],known=known)
        with np.load(output) as data:
            order,known=data["local"],data["known"]
            np.testing.assert_array_equal(eligible[order],data["rows"])
            np.testing.assert_array_equal(known,new_oracle().query(eligible[order]))
        assert len(order)==len(np.unique(order))==1400 and len(t.read(trace_path))==13
        nearest=neighbors(raw,test,order)
        for slot,b in enumerate(BUDGETS):
            assert set(np.unique(nearest[slot])).issubset(set(order[:b]))
            val=100*np.mean(observed[case][nearest[slot]]==truth)
            nnrows.append(dict(bank=bank,method=mode,condition=case,budget=b,seed=0,annotation_sha256=ann[case][1],
                test_count=len(truth),membership_key=membership(eligible[order[:b]],known[:b]),one_nn=val))
        evaluator.fit(bank,mode,case,"screen")
        print(bank,case,mode,"own-history native and nearest readouts complete",flush=True)
    output=folder/"counts"
    output.mkdir(exist_ok=True)
    write_csv(output/(case+".csv"),nnrows)


if __name__=="__main__":
    arg=argparse.ArgumentParser()
    arg.add_argument("stage",choices=["graph","run"])
    arg.add_argument("bank",choices=["byol","simclr","imagenet50"])
    arg.add_argument("index",nargs="?",type=int)
    args=arg.parse_args()
    t.CASES=CASES
    if args.stage=="graph":
        prepare_graph(args.bank)
    else:
        run(args.bank,CASES[args.index])
