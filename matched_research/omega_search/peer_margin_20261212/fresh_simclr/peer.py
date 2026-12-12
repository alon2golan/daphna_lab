"""Original U-Herding student with a graph peer controlling only its margin sign."""
import argparse
import ast
import hashlib
import inspect
import json
from pathlib import Path
import sys
import tempfile

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import cg
import torch
import torch.nn.functional as F

ROOT=Path(__file__).resolve().parent
LAB=ROOT.parent.parent
sys.path.insert(0,str(LAB/"prototype_jackknife_20261212"))
from orders import CASES, DATA, FULL, checked_inputs, gaussian_batch, publish, sha
sys.path.insert(0,str(FULL))
from evaluate_full import native,config

CACHE=Path("/private/tmp/peer-margin-fresh-simclr-20261212")
GRAPH_FILE=Path("/private/tmp/asym-prototype-full-simclr-20261212/graph.npz")
DIFFUSION=LAB/"prototype_diffusion_control_20261211/diffusion.py"
GRAPH_SHA="eb30c9ffcd54338687c6d85ac454ef1d6d22b8685bd16ce4f44c32ca6a8fe9bf"
SOLVER_SHA="e2eeefe69a016971639c63205d8781ed3067b10980df70acf4b364f435869c74"
EVALUATE_SHA="048aa776af50a9a8f2e04401d401ca22f341ef2a0b238cdb0570f188b75b90dc"
METHODS=("signed_peer","rescue_peer")
BUDGET=1400


def weight(stock, student, teacher, treatment):
    if treatment=="uherding":
        return stock
    disagree=student!=teacher
    if treatment=="rescue_peer":
        return np.where(disagree,1.,stock)
    if treatment=="signed_peer":
        return np.where(disagree,2.-stock,stock)
    raise ValueError(treatment)


def certify():
    margin=np.array([0.,.7,0.,.7,1.,1.])
    student=np.array([3,3,3,3,0,0])
    peer=np.array([3,3,4,4,0,9])
    for treatment,reference in {
        "uherding":[1,.3,1,.3,0,0],
        "rescue_peer":[1,.3,1,1,0,1],
        "signed_peer":[1,.3,1,1.7,0,2]}.items():
        np.testing.assert_allclose(weight(1-margin,student,peer,treatment),reference,rtol=0,atol=1e-15)
        np.testing.assert_array_equal(weight(1-margin,student,student,treatment),1-margin)


def atomic_json(file,value):
    tmp=file.with_suffix(".pending")
    tmp.write_text(json.dumps(value,indent=2)+"\n")
    tmp.replace(file)


def hash_array(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def cache_key(fingerprint,order,labels):
    h=hashlib.sha256(fingerprint.encode())
    h.update(order.astype("<i8",copy=False).tobytes())
    h.update(labels.astype("<i4",copy=False).tobytes())
    return h.hexdigest()


def solver():
    assert sha(DIFFUSION)==SOLVER_SHA
    source=DIFFUSION.read_text()
    node=next(v for v in ast.parse(source).body if isinstance(v,ast.FunctionDef) and v.name=="solve")
    scope={"torch":torch}
    exec(compile(ast.get_source_segment(source,node),str(DIFFUSION),"exec"),scope)
    return scope["solve"]


def classifier():
    ev=native.evaluate
    path=Path(inspect.getfile(ev.calibrated_margin))
    assert sha(path)==EVALUATE_SHA
    code=inspect.getsource(ev.calibrated_margin)
    state={}
    def capture(values,axis):
        probs=ev.softmax(values,axis=axis)
        state["top"]=np.argmax(probs,axis=1).astype(np.int16)
        state["u"]=native.study.margin_weights(probs)
        return probs
    scope=dict(ev.__dict__)
    scope["softmax"]=capture
    scope["logits"]=lambda model,features:ev.logits(model,features,device="cpu")
    exec(compile(code.replace('"cuda"','"cpu"'),str(path),"exec"),scope)
    fn=scope["calibrated_margin"]
    def run(x,z,selected,observed,cfg):
        state.clear()
        with tempfile.TemporaryDirectory(dir=CACHE) as folder:
            u,info=fn(x,z,selected,observed,cfg,Path(folder)/"fit")
        np.testing.assert_array_equal(u,state["u"])
        assert u.shape==(len(z),) and np.all((0<=u)&(u<=1))
        return u,state["top"],float(info["temperature"]),float(info["validation_ece"])
    return run


class PeerExperiment:
    def __init__(self):
        CACHE.mkdir(exist_ok=True)
        (ROOT/"orders").mkdir(exist_ok=True)
        (ROOT/"rounds").mkdir(exist_ok=True)
        (ROOT/"u_replay").mkdir(exist_ok=True)
        self.rows,self.cases=checked_inputs()
        self.raw=np.load(DATA/"eligible.npy")
        self.z=native.norm(self.raw)
        self.cfg=config()
        self.student=classifier()
        self.solve=solver()
        self.matrix=sparse.load_npz(GRAPH_FILE).tocsr()
        assert sha(GRAPH_FILE)==GRAPH_SHA and self.matrix.shape==(len(self.rows),len(self.rows))
        np.testing.assert_array_equal(self.matrix.diagonal(),np.ones(len(self.rows)))
        difference=self.matrix-self.matrix.T
        assert np.abs(difference.data).max(initial=0)<2e-7
        self.graph=torch.sparse_csr_tensor(torch.tensor(self.matrix.indptr,dtype=torch.int32),
            torch.tensor(self.matrix.indices,dtype=torch.int32),torch.from_numpy(self.matrix.data),size=self.matrix.shape)
        self.first_graph=True
        self.kernel=np.load(DATA/"kernel.npy",mmap_mode="r")
        self.edges=sparse.load_npz(DATA/"unit_positive_edges.npz")
        self.warm=np.load(DATA/"orders/maxherding.npy")[:100]
        common=json.loads((FULL/"manifest.json").read_text())
        self.fingerprint="|".join((GRAPH_SHA,SOLVER_SHA,EVALUATE_SHA,common["files"]["eligible"],sha(Path(__file__))))

    @torch.inference_mode()
    def graph_prediction(self,order,labels):
        cls,inv,counts=np.unique(labels,return_inverse=True,return_counts=True)
        yy=torch.zeros((len(self.rows),len(cls)),dtype=torch.float32)
        yy[torch.from_numpy(order),torch.from_numpy(inv)]=torch.tensor(1/counts[inv],dtype=torch.float32)
        torch.testing.assert_close(yy.sum(0),torch.ones(len(cls)),atol=1e-5,rtol=0)
        out=self.solve(self.graph,yy)
        if self.first_graph:
            true=cg(self.matrix.astype(np.float64),yy[:,0].numpy().astype(float),maxiter=20,rtol=1e-6)[0]
            np.testing.assert_allclose(out[:,0].numpy(),true,rtol=3e-4,atol=3e-6)
            self.first_graph=False
        mass=out.clamp_min(0)
        assert torch.isfinite(mass).all()
        zero=int((mass.sum(1)==0).sum())
        pred=cls[F.normalize(mass,p=1,dim=1).argmax(1).numpy()].astype(np.int16)
        return pred,zero

    def predictions(self,order,labels,need_graph):
        key=cache_key(self.fingerprint,order,labels)
        student_file=CACHE/(key+".student.npz")
        if student_file.is_file():
            with np.load(student_file) as f:
                u,student,tau,ece=f["u"],f["student"],float(f["tau"]),float(f["ece"])
        else:
            u,student,tau,ece=self.student(self.raw,self.z,order,labels,self.cfg)
            with tempfile.NamedTemporaryFile(dir=CACHE,suffix=".npz",delete=False) as file:
                name=Path(file.name)
                np.savez_compressed(file,u=u,student=student,tau=tau,ece=ece)
            name.replace(student_file)
        if not need_graph:
            return u,student,None,tau,ece,None
        graph_file=CACHE/(key+".peer.npz")
        if graph_file.is_file():
            with np.load(graph_file) as f:
                teacher,zero=f["teacher"],int(f["zero"])
        else:
            teacher,zero=self.graph_prediction(order,labels)
            with tempfile.NamedTemporaryFile(dir=CACHE,suffix=".npz",delete=False) as file:
                name=Path(file.name)
                np.savez_compressed(file,teacher=teacher,zero=zero)
            name.replace(graph_file)
        return u,student,teacher,tau,ece,zero

    def acquire(self,case,method):
        draw,digest,observed=self.cases[case]
        u_order=np.load(DATA/"orders"/f"uherding_{case}_{draw}.npy")
        np.testing.assert_array_equal(u_order[:100],self.warm)
        reference=method=="uherding"
        path=(ROOT/("u_replay" if reference else "orders"))/f"{case}_{method}.npz"
        selected=self.warm.copy()
        if path.exists():
            with np.load(path) as f:
                selected=f["local"]
                np.testing.assert_array_equal(f["known"],observed[selected])
                np.testing.assert_array_equal(f["rows"],self.rows[selected])
        if len(selected)==BUDGET:
            if reference:
                np.testing.assert_array_equal(selected,u_order)
            return
        covered=np.zeros(len(self.rows))
        for start in range(0,len(selected),25):
            np.maximum(covered,self.kernel[selected[start:start+25]].max(0),out=covered)
        publish(path,selected,self.rows,observed)
        while len(selected)<BUDGET:
            b=len(selected)
            u,student,teacher,tau,ece,zero=self.predictions(selected,observed[selected],not reference)
            weights=weight(u,student,teacher,method)
            if b==100 and not reference:
                replay=gaussian_batch(self.edges,covered.copy(),selected,u,100)
                np.testing.assert_array_equal(replay,u_order[100:200])
            result=np.asarray(gaussian_batch(self.edges,covered,selected,weights,100))
            if reference:
                np.testing.assert_array_equal(result,u_order[b:b+100])
            rec=dict(condition=case,draw=draw,method=method,input_labels=b,annotation_sha256=digest,
                student_top_sha256=hash_array(student),native_weight_sha256=hash_array(u),
                fitted_weight_sha256=hash_array(weights),picked_local_rows=result.tolist(),
                mean_weight=float(weights.mean()),temperature=tau,validation_ece=ece)
            if not reference:
                d=student!=teacher
                rec.update(teacher_top_sha256=hash_array(teacher),graph_zero_rows=zero,disagreements=int(d.sum()),
                    mean_margin_on_disagreements=float((1-u[d]).mean()) if d.any() else None,
                    chosen_disagreements=int(d[result].sum()))
            atomic_json(ROOT/"rounds"/f"{case}_{method}_{b}.json",rec)
            selected=np.r_[selected,result]
            assert len(np.unique(selected))==len(selected)
            publish(path,selected,self.rows,observed)
            print(case,method,len(selected),flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("cases",nargs="+",choices=CASES)
    ap.add_argument("--methods",nargs="+",choices=("signed_peer","rescue_peer","uherding"),default=METHODS)
    args=ap.parse_args()
    certify()
    runner=PeerExperiment()
    for case in args.cases:
        for method in args.methods:
            runner.acquire(case,method)
