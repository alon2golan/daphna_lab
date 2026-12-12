"""Run independent full trajectories with the authors' sampled adaptive U-Herding selector."""
import argparse
import csv
import hashlib
import importlib.util
import json
from pathlib import Path
import pickle
import shutil
import tempfile

import numpy as np
import torch
import grid
from native import worker
from snapshot_io import use_copied_inputs
import transfer
from exploratory_nn import neighbors
from leverage_weights import changed_selector,certify,sha

ROOT=Path(__file__).resolve().parent
P=Path("/cs/labs/daphna/tomn/projects")
RELEASE=P/"cifar100_published_uherding_byol_20261203"
PAPER=P/"prototype_paper_controls_20261211"
SOURCE=P/"graph_variance_weight_20261211"
CASES=("clean","sym20","sym30","sym40","sym50","asym20","asym30","asym40","asym50","cifar100n")
METHODS=("hidden_margin","paired_margin","hidden_only","raw_margin")
BUDGETS=tuple(range(100,1401,100))
WRAPPER_PIN="11f6de6a2dedafee88fbfac0bac25e1cf399063d1971b59f2d4a3bb9e5337275"


def journal(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(".pending")
    tmp.write_text(json.dumps(data,indent=2)+"\n");tmp.replace(path)


def write_csv(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(".pending")
    with tmp.open("w") as file:
        w=csv.DictWriter(file,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
    tmp.replace(path)


def binding(bank):
    f=RELEASE/"run.py"
    assert transfer.sha(f)==WRAPPER_PIN
    code=f.read_text()
    if bank=="imagenet50":
        assert code.count('"CIFAR100"')==2
        code=code.replace('"CIFAR100"','"IMAGENET50"')
    ns=dict(__name__="pinned_released_binding",__file__=str(f))
    exec(compile(code,str(f),"exec"),ns)
    ns["verified_source"]()
    return ns


class Experiment:
    def __init__(self,bank,case):
        transfer.CASES=CASES
        _,src,view,self.eligible,ann,observed,self.truth=transfer.archive(bank)
        self.bank=bank;self.case=case;self.folder=ROOT/bank
        self.folder.mkdir(exist_ok=True)
        self.annotation=ann[case][1]
        self.oracle=worker.AcquiredOracle(ann[case][0],self.eligible,self.annotation)
        self.x=np.load(view/"train_features.npy",mmap_mode="r")
        self.test=np.load(view/"test_features.npy",mmap_mode="r")
        self.unit=worker.a.unit_features(self.x)
        self.ds=torch.utils.data.TensorDataset(torch.from_numpy(self.unit),torch.zeros(len(self.unit),dtype=torch.long))
        self.cfg=grid.config() if bank=="imagenet50" else None
        if self.cfg is None:
            use_copied_inputs(worker.evaluate.inputs)
            _,eligible,self.cfg=worker.load_data(src,worker.checked_plan(src))
            np.testing.assert_array_equal(eligible,self.eligible)
        assert (self.cfg.RNG_SEED,self.cfg.OPTIM.MAX_EPOCH,self.cfg.MODEL.NUM_CLASSES)==(0,300,50 if bank=="imagenet50" else 100)
        self.lib=binding(bank)
        self.base,self.count=self.lib["released_selector"](self.x)
        prior=SOURCE/"released_controls" if case.startswith("asym") else PAPER
        self.archive_file=prior/bank/"orders"/case/"released_uherding.npz"
        with np.load(self.archive_file) as f:
            self.archive=f["local"]
            np.testing.assert_array_equal(f["rows"],self.eligible[self.archive])
            np.testing.assert_array_equal(f["known"],observed[case][self.archive])
        assert len(self.archive)==len(np.unique(self.archive))==1400
        self.prior_rounds=(P/"released_u_imagenet_20261211/rounds" if
            bank=="imagenet50" and case=="clean" else prior/bank/"rounds"/case)
        manifest=SOURCE/bank/"evaluation_manifest.json"
        record=json.loads(manifest.read_text())
        assert record["feature_sha256"]==transfer.sha(view/"train_features.npy") and record["annotations"][case][1]==self.annotation
        assert record["eligible_sha256"]==transfer.sha(src/"inputs/eligible.npy")
        dest=self.folder/"evaluation_manifest.json"
        try:dest.symlink_to(manifest)
        except FileExistsError:assert transfer.sha(dest)==transfer.sha(manifest)

    def round(self,method,rng,chosen,known,left):
        b=len(chosen)+100
        trace=dict(mode=method,input=len(chosen),reference_prefix=bool(np.array_equal(chosen,self.archive[:len(chosen)])))
        with tempfile.TemporaryDirectory() as d:
            temp=Path(d)
            source=self.prior_rounds/f"{b:04d}"/"probe"
            meta=source/"training_summary.json"
            copied=len(chosen)>0 and trace["reference_prefix"] and meta.is_file() and (source/"best.pt").is_file()
            if copied:
                probe=temp/"probe";probe.mkdir()
                for n in ("training_summary.json","best.pt"):shutil.copyfile(source/n,probe/n)
                trace["probe_sha256"]=transfer.sha(probe/"best.pt")
            trace["archived_classifier"]=bool(copied)
            cls=changed_selector(self.base,method,trace)
            q,can,delta,tau=self.lib["choose"](cls,self.count,rng,self.x,self.unit,self.ds,self.cfg,chosen,known,left,temp)
            if len(chosen):
                with (temp/"uncertainty.pkl").open("rb") as f:ordinary=pickle.load(f)[-1]
                assert np.all(ordinary[:len(chosen)]==0) and len(ordinary)==len(can)+len(chosen)
                observed_hash=sha(ordinary)
                if "native_margin_sha256" in trace: assert trace["native_margin_sha256"]==observed_hash
                trace["native_margin_sha256"]=observed_hash
                if "effective_weight_sha256" not in trace:trace["effective_weight_sha256"]=observed_hash
                if "probe_sha256" not in trace:trace["probe_sha256"]=transfer.sha(temp/"probe/best.pt")
        trace.update(candidate_sha256=sha(can),bandwidth=float(delta),temperature=float(tau),
                     candidate_count=len(can),device=torch.cuda.get_device_name(0),ordered_match_to_archive=bool(np.array_equal(q,self.archive[b-100:b])),
                     next_archive_overlap=len(np.intersect1d(q,self.archive[b-100:b])))
        return np.asarray(q,dtype=np.int64),np.asarray(can,dtype=np.int64),trace

    def warm(self):
        f=self.folder/"cold.npz"
        with np.load(f) as h:return h["q"],h["can"]

    def certify(self):
        certify()
        first_path=self.folder/"cold.npz"
        left=np.arange(len(self.eligible),dtype=np.int64)
        nothing=np.empty(0,dtype=np.int64)
        r1=np.random.RandomState(0)
        first,can,tr=self.round("paired_margin",r1,nothing,nothing,left)
        np.testing.assert_array_equal(can,np.random.RandomState(0).permutation(left)[:self.count(0,100,35000)])
        np.testing.assert_array_equal(first,self.archive[:100])
        left=np.setdiff1d(left,first)
        y=self.oracle.query(self.eligible[first])
        r2=np.random.RandomState();r2.set_state(r1.get_state())
        orig,can1,t1=self.round("paired_margin",r1,first,y,left)
        ident,can2,t2=self.round("identity_probe",r2,first,y,left)
        np.testing.assert_array_equal(orig,ident);np.testing.assert_array_equal(can1,can2)
        assert t1["bandwidth"]==t2["bandwidth"] and t1["temperature"]==t2["temperature"]
        assert t1["probe_sha256"]==t2["probe_sha256"] and t1["native_margin_sha256"]==t2["native_margin_sha256"]
        probe=self.prior_rounds/"0200/history.npz"
        with np.load(probe) as h:
            np.testing.assert_array_equal(can1,h["can"] if "can" in h else h["candidate"])
        worker.study.save_npz(first_path,q=first,can=can)
        journal(self.folder/"certified.json",dict(bank=self.bank,cold_matches_archive=True,unchanged_and_interposed_200_identical=True,
              fresh_ordered_200_equals_archive=bool(np.array_equal(orig,self.archive[100:200])),first=tr,second=t1,identity=t2))
        print("Certified",self.bank,flush=True)

    def run(self,method):
        cert=json.loads((self.folder/"certified.json").read_text())
        assert cert["unchanged_and_interposed_200_identical"] and cert["cold_matches_archive"]
        rng=np.random.RandomState(0);check=np.random.RandomState(0)
        selected=np.empty(0,dtype=np.int64);known=selected.copy();left=np.arange(len(self.eligible))
        trace=[]
        for b in BUDGETS:
            dest=self.folder/"rounds"/self.case/method
            dest.mkdir(parents=True,exist_ok=True)
            checkpoint=dest/f"{b:04d}.npz";meta=dest/f"{b:04d}.json"
            expected=check.permutation(left)[:self.count(len(selected),100,35000)]
            if checkpoint.is_file() and meta.is_file():
                with np.load(checkpoint) as h:
                    np.testing.assert_array_equal(h["previous"],selected)
                    q,can,ys=h["q"],h["can"],h["y"]
                np.testing.assert_array_equal(can,rng.permutation(left)[:len(can)])
                np.testing.assert_array_equal(ys,self.oracle.query(self.eligible[q]))
                record=json.loads(meta.read_text())
            else:
                if not len(selected):
                    q,can=self.warm()
                    np.testing.assert_array_equal(can,rng.permutation(left)[:len(can)])
                    np.testing.assert_array_equal(q,self.archive[:100])
                    record=dict(cert["first"],mode=method,shared_released_start=True)
                else:q,can,record=self.round(method,rng,selected,known,left)
                ys=self.oracle.query(self.eligible[q])
                worker.study.save_npz(checkpoint,previous=selected,q=q,can=can,y=ys)
                journal(meta,record)
            np.testing.assert_array_equal(can,expected)
            assert len(np.unique(q))==len(q)==100 and np.isin(q,can).all() and not np.isin(q,selected).any()
            selected=np.r_[selected,q];known=np.r_[known,ys];left=np.setdiff1d(left,q)
            trace.append(record)
            torch.cuda.empty_cache()
            print(self.bank,self.case,method,b,record["bandwidth"],flush=True)
        out=self.folder/"evaluation/orders"/self.case;out.mkdir(parents=True,exist_ok=True)
        worker.study.save_npz(out/f"{method}.npz",local=selected,rows=self.eligible[selected],known=known)
        gallery=neighbors(self.x,self.test,selected)
        full=np.full(len(self.eligible),-1,dtype=int);full[selected]=known
        assert np.isin(gallery,selected).all()
        scores=[]
        for ix,b in enumerate(BUDGETS):
            scores.append(dict(bank=self.bank,method=method,condition=self.case,seed=0,budget=b,annotation_sha256=self.annotation,
                test_count=len(self.truth),membership_key=worker.study.membership_key(self.eligible[selected[:b]],known[:b]),
                one_nn=100*np.mean(full[gallery[ix]]==self.truth)))
        write_csv(self.folder/"nearest"/f"{self.case}_{method}.csv",scores)
        journal(self.folder/"certificates"/f"{self.case}_{method}.json",dict(bank=self.bank,method=method,condition=self.case,
            annotation_sha256=self.annotation,arc_order_sha256=transfer.sha(self.archive_file),local_order_sha256=sha(selected),
            full_archived_order_equal=bool(np.array_equal(selected,self.archive)),rounds=trace))


def fit(bank,case,method,scope):
    src=SOURCE/"evaluate.py"
    spec=importlib.util.spec_from_file_location("verified_frozen_evaluator",src)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    module.ROOT=ROOT;module.METHODS=METHODS
    module.fit(bank,method,case,scope)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("action",choices=("certify","acquire","screen","full"));p.add_argument("bank",choices=("imagenet50","simclr"))
    p.add_argument("index",nargs="?",type=int,default=0)
    a=p.parse_args()
    candidates=CASES[:-1] if a.bank=="imagenet50" else CASES
    method=METHODS[a.index%len(METHODS)];case=candidates[a.index//len(METHODS)]
    if a.action=="certify":Experiment(a.bank,"clean").certify()
    elif a.action=="acquire":Experiment(a.bank,case).run(method)
    else:fit(a.bank,case,method,a.action)
