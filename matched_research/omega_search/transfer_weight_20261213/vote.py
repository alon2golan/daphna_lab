"""Change only the target weights. The prototype votes use the eligible training pool."""
import hashlib
import inspect
import sys
import textwrap

import numpy as np

from tasks import HERE
from ambiguity import product
from adaptive_weight import route_byol,digest
from stress import LIB,link
from otherball import geometry
import multiclass
import opportunity
import rivals
import committee
import quadratic

ROOT=HERE/"votes"
NEW=("conditional","pairvote")
SINGLE=("either",*multiclass.KINDS,*opportunity.KINDS,*rivals.KINDS,*committee.KINDS)
KERNELS=("release","pc","max")
NEAR={"simclr":"b0b1091e9b9aa94fb59ae83b6a638a142c88f625ff3c5fdf20f23509e74ac7a4",
      "byol":"9596aab84159cd19467093d47064f5ce85a0f9a4eb5523790606a16d4315bec4",
      "imagenet50":"7f62eca644252292886ba85656f1304823232d9561622d028101c483857ccc56"}


def jobs():
    for kind in (*NEW,"regret","total"):
        yield "imagenet50","clean",kind+"_release"
    for kind in NEW:
        for bank in ("byol","simclr","imagenet50"):
            yield bank,"clean",kind+"_pc"
    for arm in ("total_pc","either_pc"):
        yield "imagenet50","clean",arm
    for kind in NEW:
        for bank in ("imagenet50","byol","simclr"):
            yield bank,"clean",kind+"_max"
    for bank in ("byol","simclr"):
        for kind in (*NEW,"regret","total"):
            yield bank,"clean",kind+"_release"
    for bank in ("byol","simclr"):
        for kind in NEW:
            for kernel in ("pc","max","release"):
                yield bank,"cifar100n",kind+"_"+kernel
        for kind in ("regret","total"):
            yield bank,"cifar100n",kind+"_release"


def weight(p,votes,kind,counts=None,size=None):
    """q is the histogram of 13 local prototype predictions."""
    if kind in multiclass.KINDS:return multiclass.weigh(p,kind)
    if kind in rivals.KINDS:return rivals.weigh(p,kind)
    if kind in committee.KINDS:return committee.weigh(p,votes,kind)
    if kind in quadratic.KINDS:
        result,info=quadratic.weigh(p,votes,kind)
        info["vote_sha256"]=digest(votes)
        return result,info
    u=product.binary.chance.uncertainty(p,"chance_margin")
    if kind in opportunity.KINDS:return opportunity.weigh(u,kind,counts,size)
    g=u*(2-u)
    if kind=="either":
        return g,{"mean_gini":float(g.mean())}
    r,m=product.regret.score(p,votes,"regret_max")
    if kind=="conditional":
        w=r+(1-m)*g
    elif kind=="pairvote":
        top=np.partition(p,-2,axis=1)
        a,b=top[:,-1],top[:,-2]
        picked=np.take_along_axis(p,votes,axis=1)
        # A tie among runners-up splits the second-class vote equally.
        first=(picked==a[:,None]).mean(axis=1)
        second=(picked==b[:,None]).mean(axis=1)/(p==b[:,None]).sum(axis=1)
        gap=np.where(a>b,first-second,0.)
        w=.5*(1-(1-u)*gap)
    elif kind=="regret":
        w=r
    elif kind=="total":
        w=r+(1-m)
    else:
        raise ValueError(kind)
    assert np.isfinite(w).all() and w.min()>=-1.e-9 and w.max()<=1+1.e-9
    return np.clip(w,0,1),dict(mean_regret=float(r.mean()),mean_mode=float(m.mean()),
                               mean_gini=float(g.mean()),vote_sha256=digest(votes))


class FullPool(product.Product):
    def __init__(self,arm):
        self.kind,self.kernel=arm.split("_")
        self.needs_teacher=self.kind not in SINGLE

    def setup_max(self,state,near):
        if self.kind in opportunity.KINDS:
            return super().setup_max(state,near)
        self.stats={"fallback":0}

    def score(self,p,margin,ids,arm,votes=None):
        assert arm==self.kind+"_"+self.kernel and self.needs_teacher==(votes is not None)
        np.testing.assert_allclose(product.binary.chance.uncertainty(p,"uherding"),margin,atol=1.e-6)
        counts=None
        if self.kind in committee.KINDS:
            votes=self.additional
            del self.additional
        if self.kind in opportunity.KINDS:
            if self.kernel=="pc":
                floor=np.zeros(len(p))
                floor[self.graph[ids].indices]=1.
            else:floor=self.state.coverage
            counts=opportunity.sparse_counts(self.graph,floor,ids)
        w,info=weight(p,votes,self.kind,counts,len(p)-len(ids))
        info["fallbacks_so_far"]=int(self.stats["fallback"])
        return w,info


def hook(base,chosen,votes,kind,trace,identity=False):
    """Alter the original uncertainty vector once per round, after calibration."""
    import torch
    code=textwrap.dedent(inspect.getsource(base.select_samples))
    needle="uncertainties = orig_uncertainties\n"
    assert code.count(needle)==1
    extra=",max_embedding" if kind in opportunity.KINDS else ""
    code=code.replace(needle,"uncertainties = self.apply_weight(orig_uncertainties,logit_total"+extra+")\n")
    ns={}
    exec(compile(code,inspect.getsourcefile(base.select_samples),"exec"),base.select_samples.__globals__,ns)
    greedy=ns["select_samples"]

    class Replace(base):
        def select_samples(self):
            return greedy(self) if len(self.lSet) else base.select_samples(self)

        def apply_weight(self,original,logits,floor=None):
            if identity:return original
            if hasattr(self,"frozen_vote_weight"):return self.frozen_vote_weight
            order=self.relevant_indices
            n=len(chosen)
            np.testing.assert_array_equal(order[:n],chosen)
            raw=original.detach().cpu().numpy().ravel()
            assert len(raw)==len(order) and (raw[:n]==0).all()
            p=logits.softmax(1).detach().cpu().numpy().astype(np.float64)
            np.testing.assert_allclose(p.sum(1),1.,atol=4.e-6,rtol=0)
            p/=p.sum(1,keepdims=True)
            np.testing.assert_allclose(product.binary.chance.uncertainty(p[n:],"uherding"),raw[n:],atol=2.e-6)
            w=np.zeros_like(raw)
            selected=None if kind in SINGLE else votes[order[n:]]
            if kind in committee.KINDS:selected=votes[0][order[n:]],votes[1]
            counts=opportunity.dense_counts(self.kernel_all,floor,n) if floor is not None else None
            w[n:],info=weight(p[n:],selected,kind,counts,len(order)-n)
            fallback=not np.any(w[n:]>1.e-12)
            if fallback:w=raw.copy()
            trace.update(info)
            trace.update(formula=kind,native_margin_sha256=digest(raw),effective_weight_sha256=digest(w),
                         mean_weight=float(w[n:].mean()),fallback=bool(fallback),neighbors="full eligible")
            self.frozen_vote_weight=torch.as_tensor(w,device=original.device).reshape_as(original)
            return self.frozen_vote_weight
    return Replace


def release(bank,case,arm,stage):
    for f in ("cold.npz","certified.json"):
        link(LIB/"transfer_uncertainty_20261212/released"/bank/f,ROOT/bank/f)
    prior=LIB/"classifier_leverage_20261212"
    sys.path[:]=[str(prior)]+[p for p in sys.path if str(HERE)!=p]
    lab=product.binary.pinned(prior/"study.py","b606a888ac474ce3c728ed08e1a7f43acba49b817a9ad72bfa81c9b04ea7cdeb","vote_release")
    lab.ROOT,lab.METHODS=ROOT,(arm,)
    if bank=="byol":route_byol(lab,case)
    if stage=="screen":
        proto=(LIB/"prototype_maxherding_20261211"/bank if bank=="imagenet50"
               else LIB/"prototype_transfer_20261211/confirmation"/bank)/"geometry"
        t=lab.transfer
        assert t.sha(proto/"local_train.npy")==t.read(proto/"manifest.json")["files"]["local_train.npy"]
        local=np.load(proto/"local_train.npy",mmap_mode="r")
        nn_path=LIB/"npc_region_agreement_20261212"/bank/"neighbors.npy"
        assert t.sha(nn_path)==NEAR[bank]
        near=np.load(nn_path)
        assert near.shape==(len(local),13) and not np.any(near==np.arange(len(near))[:,None])
        pred=t.original(False)["predict"]

        class Experiment(lab.Experiment):
            def round(self,method,rng,chosen,known,left):
                assert len(self.eligible)==len(local) and method==arm
                votes=None if arm.split("_")[0] in SINGLE else pred(local,local,chosen,known)[near]
                if len(chosen) and arm.split("_")[0] in committee.KINDS:
                    votes=committee.release_predictions(lab,self,chosen,known)
                def changed(base,which,trace):
                    assert which==method
                    return hook(base,chosen,votes,method.split("_")[0],trace)
                lab.changed_selector=changed
                return super().round(method,rng,chosen,known,left)

        Experiment(bank,case).run(arm)
    lab.fit(bank,case,arm,stage)


def all_jobs():
    combined=[*jobs(),*multiclass.jobs(),*opportunity.jobs(),*rivals.jobs(),*committee.jobs(),*quadratic.jobs()]
    assert len(combined)==len(set(combined))
    return set(combined)


def run(i,stage="screen",group="vote"):
    rows=[tuple(r.split()) for r in (HERE/(group+".txt")).read_text().splitlines()]
    if group=="vote":assert rows==list(jobs())
    if group=="multiclass":assert rows==list(multiclass.jobs())
    bank,case,arm=rows[i]
    if group=="opportunity":assert rows==list(opportunity.jobs())
    if group=="rivals":assert rows==list(rivals.jobs())
    if group=="committee":assert rows==list(committee.jobs())
    if group=="quadratic":assert rows==list(quadratic.jobs())
    assert (bank,case,arm) in all_jobs()
    if bank!="imagenet50":assert (bank,"cifar100n",arm) in all_jobs()
    link(HERE/"archive_native.csv",ROOT/"archive_native.csv")
    link(HERE/bank/"evaluation_manifest.json",ROOT/bank/"evaluation_manifest.json")
    if arm.endswith("_release"):
        release(bank,case,arm,stage)
    else:
        assert hashlib.sha256((HERE/"run_regret.py").read_bytes()).hexdigest()=="d358687a72da5228b1361fb7837fd55c749fabda6c4d96ceb97c371b3ee7f8ab"
        import run_regret as core
        assert core.NEAR==NEAR
        core.ROOT,core.ARMS=ROOT,(arm,)
        policy=FullPool(arm)
        if policy.kind in committee.KINDS:
            core.native_posterior=committee.capture(core.native_posterior,policy)
        if bank=="imagenet50" and arm.endswith("_pc"):
            policy.ball_geometry=lambda eligible,nn:geometry(bank,"pc_r085",eligible)
        core.run(bank,case,arm,stage,external=policy)


def check():
    rng=np.random.default_rng(617)
    for c in (3,50,100):
        p=rng.dirichlet(np.ones(c),100)
        v=rng.integers(0,c,size=(100,13))
        q=np.stack([np.bincount(r,minlength=c)/13 for r in v])
        best=np.argsort(-p,axis=1)[:,:2]
        a,b=np.take_along_axis(p,best,axis=1).T
        tail=(1-a-b)/(c-2)
        aa,bb=a-tail,b-tail
        g=4*aa*bb/(aa+bb)**2
        h,j=np.take_along_axis(q,best,axis=1).T
        p1=aa/(aa+bb)
        q1=h+.5*(1-h-j)
        r=q.max(axis=1)-(p*q).sum(1)
        for name,expected in [("regret",r),("total",1-(p*q).sum(1)),("either",g),
                              ("conditional",r+(1-q.max(axis=1))*g),("pairvote",p1*(1-q1)+(1-p1)*q1)]:
            actual=weight(p,v,name)[0]
            np.testing.assert_allclose(actual,expected,atol=1.e-10)
            np.testing.assert_allclose(actual,weight(p[:,::-1],c-1-v,name)[0],atol=1.e-10)
    p=np.array([[.7,.2,.1],[.7,.2,.1],[.7,.2,.1],[.6,.2,.2],[1/3]*3])
    v=np.array([[0]*13,[1]*13,[2]*13,[1]*13,[2]*13])
    np.testing.assert_allclose(weight(p,v,"conditional")[0],1-p[np.arange(len(p)),v[:,0]])
    np.testing.assert_allclose(weight(p,v,"pairvote")[0],[1/7,6/7,.5,.75,.5])
    assert len(list(jobs()))==len(set(jobs()))==42
    for bank,case,method in jobs():
        if bank!="imagenet50":assert (bank,"cifar100n",method) in set(jobs())
        assert method.split("_")[1] in KERNELS


def check_hook():
    import torch
    class Sample:
        def select_samples(self):
            logit_total=self.logits
            max_embedding=self.kernel_all[:len(self.lSet)].max(0).values
            orig_uncertainties = self.raw
            uncertainties = orig_uncertainties
            return uncertainties
    rng=np.random.default_rng(1235)
    chosen=np.array([3,7])
    ids=np.r_[chosen,rng.permutation(np.setdiff1d(np.arange(247),chosen))]
    kernel=torch.eye(len(ids),dtype=torch.float64)
    kernel[2:34,6:61]=1.
    counts=kernel[2:,2:].numpy().sum(0).astype(int)
    p=rng.dirichlet(np.ones(4),size=len(ids))
    votes=rng.integers(0,4,(len(ids),13))
    other=rng.dirichlet(np.ones(4),size=len(ids))
    for kind in (*NEW,"regret","total",*SINGLE,*quadratic.KINDS):
        signal=(other,{}) if kind in committee.KINDS else votes
        expected=(other[ids[2:]],{}) if kind in committee.KINDS else votes[ids[2:]]
        for identical in (True,False):
            tr={}
            model=hook(Sample,chosen,signal,kind,tr,identity=identical)()
            model.lSet=chosen
            model.kernel_all=kernel
            model.relevant_indices=ids
            model.logits=torch.from_numpy(np.log(p))
            model.raw=torch.from_numpy(product.binary.chance.uncertainty(p,"uherding"))
            model.raw[:2]=0
            got=model.select_samples().numpy()
            if identical:
                np.testing.assert_array_equal(got,model.raw.numpy())
            else:
                np.testing.assert_allclose(got,np.r_[0.,0.,weight(p[2:],expected,kind,counts,len(counts))[0]])
                assert not tr["fallback"]
                model.logits.zero_()
                np.testing.assert_array_equal(model.select_samples().numpy(),got)


if __name__=="__main__":
    check()
    if len(sys.argv)==1:
        for row in jobs():print(*row)
    else:run(int(sys.argv[1]))
