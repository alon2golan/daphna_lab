"""Patch only the effective target weight, with the released U-Herding kernel untouched."""
import hashlib
import inspect
import sys
import textwrap

import numpy as np
from scipy.sparse import csr_matrix

from ambiguity import product
from tasks import HERE

LIB=HERE.parent


def digest(arr):
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()


def geometry(kernel,coverage,n,block=128,unit=None,trace=None):
    """Use exact released gains in sparse form. Never form another N by N dense matrix."""
    import torch
    N=len(coverage)
    assert kernel.shape==(N,N) and 0<n and N>=14
    near=np.empty((N,13),dtype=np.int64)
    cols,vals=[],[]
    counts=np.empty(N,dtype=np.int64)
    floor=coverage.detach().cpu().numpy().astype(float)
    if unit is not None:
        assert len(unit)==N
        features=torch.as_tensor(np.ascontiguousarray(unit),device=kernel.device,dtype=torch.float32)
        features=torch.nn.functional.normalize(features,dim=1)
        underflow=0
    for lo in range(0,N,block):
        hi=min(lo+block,N)
        tile=kernel[lo:hi]
        this=tile.clone()
        k=torch.arange(hi-lo,device=kernel.device)
        this[k,k+lo]=-1
        if unit is None:
            near[lo:hi]=this.topk(13,dim=1).indices.cpu().numpy()
        else:
            # A tiny released bandwidth can turn most distinct similarities into
            # identical floating-point zeros. Rank by cosine before the RBF.
            underflow+=int((this.topk(13,dim=1).values[:,-1]<=torch.finfo(this.dtype).tiny).sum().item())
            cosine=features[lo:hi] @ features.T
            cosine[k,k+lo]=-torch.inf
            near[lo:hi]=cosine.topk(13,dim=1).indices.cpu().numpy()
        mask=tile>coverage
        mask[:max(0,n-lo)]=False
        mask[:,:n]=False
        rows,columns=mask.nonzero(as_tuple=True)
        vals.append(tile[rows,columns].detach().cpu().numpy())
        cols.append(columns.cpu().numpy().astype(np.int32))
        counts[lo:hi]=np.bincount(rows.cpu().numpy(),minlength=hi-lo)
    ptr=np.r_[0,np.cumsum(counts)]
    graph=csr_matrix((np.concatenate(vals),np.concatenate(cols),ptr),shape=(N,N))
    assert graph.has_canonical_format and not (near==np.arange(N)[:,None]).any()
    if unit is not None and trace is not None:
        trace.update(neighbor_source="unit cosine before RBF",underflow_rows=underflow,
                     sampled_targets=N,neighbor_digest=digest(near))
    return product.gaussian.share(graph,floor,np.arange(n),near),near


def install(base,trace,chosen,proto,identity=False,combine=None,unit=None):
    """The original selector already computes the labeled-to-target bandwidth and similarities."""
    import torch
    src=textwrap.dedent(inspect.getsource(base.select_samples))
    needle="uncertainties = orig_uncertainties\n"
    assert src.count(needle)==1
    patch=src.replace(needle,"uncertainties = self.adjust(orig_uncertainties,logit_total,max_embedding)\n")
    namespace={}
    exec(compile(patch,inspect.getsourcefile(base.select_samples),"exec"),base.select_samples.__globals__,namespace)
    original_loop=namespace["select_samples"]

    class ChangeOnlyWeight(base):
        def select_samples(self):
            return original_loop(self) if len(self.lSet) else base.select_samples(self)

        def adjust(self,ordinary,logits,maximum):
            if identity:
                return ordinary
            if hasattr(self,"batch_scores"):
                return self.batch_scores
            n=len(self.lSet)
            order=self.relevant_indices
            np.testing.assert_array_equal(order[:n],chosen)
            p=logits.softmax(1).detach().cpu().numpy().astype(float)
            np.testing.assert_allclose(p.sum(1),1.,rtol=0,atol=4e-6)
            p/=p.sum(1,keepdims=True)
            raw=ordinary.detach().cpu().numpy().ravel()
            np.testing.assert_allclose(product.binary.chance.uncertainty(p[n:],"uherding"),raw[n:],atol=2.e-6)
            s,near=geometry(self.kernel_all,maximum.ravel(),n,
                            unit=unit[order] if unit is not None else None,trace=trace)
            r,mode=product.regret.score(p,proto[order][near],"regret_max")
            w=(s*r if combine is None else combine(p,s,r)).astype(raw.dtype)
            w[:n]=0.
            peak=float(w.max())
            fallback=not np.any(w>1e-12)
            if fallback:
                w=raw.copy()
            assert np.isfinite(w).all() and w.min()>=0 and w.max()<=1.000001
            trace.update(native_margin_sha256=digest(raw),effective_weight_sha256=digest(w),
                         mean_shared=float(s.mean()),mean_regret=float(r.mean()),
                         mean_mode=float(mode.mean()),fallback=bool(fallback),
                         max_proposed_weight=peak)
            self.batch_scores=torch.as_tensor(w,device=ordinary.device).reshape_as(ordinary)
            return self.batch_scores
    return ChangeOnlyWeight


def route_byol(lab,case):
    """BYOL release histories live in the verified per-round archive."""
    import csv
    archive=LIB/"transfer_uncertainty_20261212/released/byol/reference"/case
    with (HERE/"archive_native.csv").open() as f:
        pins={int(r["budget"]):r["membership_key"] for r in csv.DictReader(f)
              if r["bank"]=="byol" and r["condition"]==case and r["seed"]=="0" and r["method"]=="released_uherding"}
    with np.load(archive/"order.npz") as d:
        for b in lab.BUDGETS:
            assert pins[b]==lab.worker.study.membership_key(d["rows"][:b],d["known"][:b])
            with np.load(archive/f"{b:04d}"/"history.npz") as original:
                np.testing.assert_array_equal(d["local"][b-100:b],original["picked"])
                np.testing.assert_array_equal(d["known"][b-100:b],original["answers"])
    lab.PAPER=HERE/"released_reference"
    root=lab.PAPER/"byol"
    for link,source in [(root/"orders"/case/"released_uherding.npz",archive/"order.npz"),
                        (root/"rounds"/case,archive)]:
        link.parent.mkdir(parents=True,exist_ok=True)
        try:link.symlink_to(source,target_is_directory=source.is_dir())
        except FileExistsError:assert link.resolve()==source.resolve()


def evaluate(bank,case,arm,stage,combine=None):
    assert (arm,combine is None) in (("cross_release",True),("exact_release",True),("blend_release",False))
    assert arm!="cross_release" or bank=="imagenet50"
    prior=LIB/"classifier_leverage_20261212"
    sys.path[:]=[str(prior)]+[p for p in sys.path if str(HERE)!=p]
    lab=product.binary.pinned(prior/"study.py","b606a888ac474ce3c728ed08e1a7f43acba49b817a9ad72bfa81c9b04ea7cdeb","released_runner")
    lab.ROOT,lab.METHODS=HERE,(arm,)
    if bank=="byol":route_byol(lab,case)
    if stage=="screen":
        root=(LIB/"prototype_maxherding_20261211"/bank if bank=="imagenet50"
              else LIB/"prototype_transfer_20261211/confirmation"/bank)/"geometry"
        t=lab.transfer
        assert t.sha(root/"local_train.npy")==t.read(root/"manifest.json")["files"]["local_train.npy"]
        embed=np.load(root/"local_train.npy",mmap_mode="r")
        pred=t.original(False)["predict"]

        class Experiment(lab.Experiment):
            def round(self,method,rng,chosen,known,left):
                assert len(embed)==len(self.eligible) and len(chosen)==len(known)
                proto=pred(embed,embed,chosen,known)
                def changed(base,name,trace):
                    assert name==method==arm
                    return install(base,trace,chosen,proto,combine=combine,
                                   unit=self.unit if bank!="imagenet50" else None)
                lab.changed_selector=changed
                return super().round(method,rng,chosen,known,left)

        Experiment(bank,case).run(arm)
    lab.fit(bank,case,arm,stage)


def check():
    import torch
    class Example:
        def select_samples(self):
            orig_uncertainties = self.uncertainty
            logit_total = self.logits
            max_embedding = self.floor[None,:]
            uncertainties = orig_uncertainties
            return uncertainties

    rng=np.random.default_rng(892)
    # A realistically tiny bandwidth converts all off-diagonal entries
    # into zeros. Cosine neighbors should still match the float64 reference.
    features=rng.normal(size=(45,50))
    unit=features/np.linalg.norm(features,axis=1,keepdims=True)
    raw=unit@unit.T
    expected=np.argsort(-raw,axis=1)[:,1:14]
    small=torch.tensor(np.exp(-np.maximum(0.,2-2*raw)/.04**2),dtype=torch.float32)
    trace={}
    _,near=geometry(small,small[0],1,block=7,unit=unit,trace=trace)
    assert trace["underflow_rows"]==45
    np.testing.assert_array_equal(near,expected)
    for n in (1,8,20):
        features=rng.normal(size=(49,3))
        d=((features[:,None]-features[None,:])**2).sum(-1)
        K=np.exp(-d/4)
        c=K[:n].max(0)
        nn=np.argsort(d,axis=1)[:,1:14]
        s=product.gaussian.share(csr_matrix(K),c,np.arange(n),nn)
        S,near=geometry(torch.tensor(K),torch.tensor(c),n,block=7)
        np.testing.assert_array_equal(near,nn)
        np.testing.assert_allclose(s,S,atol=1e-12)
        order=rng.permutation(49)
        labels=rng.integers(0,5,49)
        probs=rng.dirichlet(np.ones(5),49)
        orig=product.binary.chance.uncertainty(probs,"uherding")
        orig[:n]=0.
        r,_=product.regret.score(probs,labels[order][nn],"regret_max")
        for identity,combine in [(True,None),(False,None),(False,lambda p,s,r:s*r+(1-s)*.3)]:
            obj=install(Example,{},order[:n],labels,identity,combine)()
            obj.kernel_all=torch.tensor(K)
            obj.floor=torch.tensor(c)
            obj.lSet=order[:n]
            obj.relevant_indices=order
            obj.logits=torch.tensor(np.log(probs))
            obj.uncertainty=torch.tensor(orig)[None,:]
            actual=obj.select_samples().numpy().ravel()
            expected=orig.copy() if identity else (s*r if combine is None else combine(probs,s,r))
            expected[:n]=0
            np.testing.assert_allclose(actual,expected,rtol=1e-12,atol=1e-12)
            np.testing.assert_array_equal(obj.kernel_all.numpy(),K)
            obj.floor=torch.ones(49)
            np.testing.assert_array_equal(actual,obj.select_samples().numpy().ravel())


if __name__=="__main__":
    check()
    print("Identity, sampled target order, exact gain overlap and frozen weights passed.")
