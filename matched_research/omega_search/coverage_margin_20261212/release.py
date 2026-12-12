"""Keep the authors' sampled candidates, adaptive bandwidth and calibration."""
from pathlib import Path
import sys
import inspect
import textwrap
import numpy as np
from cover import HERE,LIB,pinned,chance


def replace(base,method,trace):
    if method=='paired_margin':
        return base
    assert method in ('released_chance','identity_probe')
    import torch
    code=textwrap.dedent(inspect.getsource(base.select_samples))
    needle='uncertainties = orig_uncertainties\n'
    assert code.count(needle)==1
    source=code.replace(needle,'uncertainties = self.replace_margin(orig_uncertainties,logit_total)\n')
    scope={}
    exec(compile(source,inspect.getsourcefile(base.select_samples),'exec'),base.select_samples.__globals__,scope)
    greedy=scope['select_samples']

    class NewWeight(base):
        def select_samples(self):
            return greedy(self) if len(self.lSet) else base.select_samples(self)
        def replace_margin(self,original,logits):
            if method=='identity_probe':
                return original
            if hasattr(self,'frozen'):
                return self.frozen
            n=len(self.lSet)
            old=original.detach().cpu().numpy().ravel()
            p=torch.softmax(logits,dim=1).detach().cpu().numpy().astype(np.float64)
            assert len(old)==len(p)==len(self.relevant_indices) and (old[:n]==0).all()
            # Undo float32 roundoff in the row mass before applying the same formula.
            np.testing.assert_allclose(p.sum(axis=1),1.,atol=4.e-6,rtol=0)
            p/=p.sum(axis=1,keepdims=True)
            np.testing.assert_allclose(chance.uncertainty(p[n:],'uherding'),old[n:],rtol=1.e-5,atol=2.e-6)
            w=np.zeros_like(old)
            w[n:]=chance.uncertainty(p[n:],'chance_margin')
            fallback=not np.any(w[n:]>0)
            if fallback:w[n:]=1.
            trace.update(native_margin_sha256=lab.sha(old),effective_weight_sha256=lab.sha(w),
                         weight_mean=float(w[n:].mean()),fallback=bool(fallback))
            self.frozen=torch.as_tensor(w,device=original.device).reshape_as(original)
            return self.frozen
    return NewWeight


if __name__=='__main__':
    chance.check()
    prior=LIB/'classifier_leverage_20261212'
    sys.path[:]=[str(prior)]+[p for p in sys.path if Path(p or '.').resolve()!=HERE]
    lab=pinned(prior/'study.py','b606a888ac474ce3c728ed08e1a7f43acba49b817a9ad72bfa81c9b04ea7cdeb','released_base')
    lab.ROOT=HERE
    lab.METHODS=('paired_margin','released_chance')
    lab.changed_selector=replace
    if sys.argv[1]=='screen':
        # Each trajectory keeps its own one-use label ledger. The identity
        # check also reads the first batch, so its ledger cannot be reused.
        lab.Experiment('imagenet50','clean').certify()
        for name in lab.METHODS:
            lab.Experiment('imagenet50','clean').run(name)
            lab.fit('imagenet50','clean',name,'screen')
    elif sys.argv[1]=='full':
        for name in lab.METHODS:
            lab.fit('imagenet50','clean',name,'full')
    else:raise ValueError(sys.argv)
