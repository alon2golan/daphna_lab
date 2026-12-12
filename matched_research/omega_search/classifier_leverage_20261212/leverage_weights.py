"""A single effective-target-weight substitution in the published greedy selector."""
import hashlib
import inspect
import textwrap

import numpy as np
from scipy.linalg import solve_triangular


def normalized(values):
    x=np.asarray(values,dtype=np.float64)
    norms=np.linalg.norm(x,axis=1,keepdims=True)
    return np.divide(x,norms,out=np.zeros_like(x),where=norms>0)


def leverage(values,labeled,block_size=256):
    """Latent Gaussian linear variance, computed with the smaller Cholesky system."""
    if not 0<labeled<len(values):
        raise ValueError("Both existing labeled points and query candidates are required")
    z=normalized(values)
    fit=z[:labeled]
    primal=z.shape[1]<=labeled
    gram=fit.T@fit if primal else fit@fit.T
    gram.flat[::len(gram)+1]+=1.
    chol=np.linalg.cholesky(gram)
    result=np.empty(len(z))
    for start in range(0,len(z),block_size):
        here=z[start:start+block_size]
        rhs=here.T if primal else fit@here.T
        whitened=solve_triangular(chol,rhs,lower=True,check_finite=False)
        variance=np.einsum("ij,ij->j",whitened,whitened)
        if not primal:
            variance=np.einsum("ij,ij->i",here,here)-variance
        result[start:start+len(here)]=variance
    if not np.isfinite(result).all() or result.min() < -1e-9 or result.max()>1+1e-9:
        raise ValueError("Invalid latent variance")
    return np.clip(result,0,1)


def certify():
    rng=np.random.default_rng(20261212)
    for n,d in ((4,11),(11,4)):
        vals=rng.normal(size=(23,d))
        vals[14]=0
        z=normalized(vals)
        inverse=np.linalg.inv(np.eye(d)+z[:n].T@z[:n])
        expected=np.sum((z@inverse)*z,axis=1)
        np.testing.assert_allclose(leverage(vals,n,block_size=3),expected,atol=1e-12,rtol=1e-12)
    toy=np.array([[1.,0.]]*9+[[1.,0.],[0.,1.],[0.,0.]])
    np.testing.assert_allclose(leverage(toy,9)[-3:],[.1,1.,0.],atol=1e-12)


def sha(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def changed_selector(base,method,trace):
    import torch
    if method=="paired_margin":
        return base
    if method not in ("hidden_margin","hidden_only","raw_margin","identity_probe"):
        raise ValueError(method)
    old=textwrap.dedent(inspect.getsource(base.select_samples))
    anchor="uncertainties = orig_uncertainties\n"
    assert old.count(anchor)==1
    body=old.replace(anchor,"uncertainties = self.effective_uncertainty(orig_uncertainties)\n")
    namespace={}
    exec(compile(body,inspect.getsourcefile(base.select_samples),"exec"),base.select_samples.__globals__,namespace)
    changed=namespace["select_samples"]

    class Effective(base):
        def select_samples(self):
            if not len(self.lSet):
                return base.select_samples(self)
            captured=[]
            self._observed_hidden=captured
            last=self.clf_model.head.network[-1]
            assert isinstance(last,torch.nn.Linear) and last.in_features==256
            def retain_input(layer,args):
                assert len(args)==1 and args[0].ndim==2
                captured.append(args[0].detach().cpu().numpy())
            hook=last.register_forward_pre_hook(retain_input) if method in ("hidden_margin","hidden_only") else None
            try:
                return changed(self)
            finally:
                if hook is not None:
                    hook.remove()

        def effective_uncertainty(self,ordinary):
            if method=="identity_probe":
                return ordinary
            if hasattr(self,"_effective"):
                return self._effective
            m=len(self.lSet)
            assert ordinary.shape==(1,len(self.relevant_indices))
            native=ordinary.detach().cpu().numpy().reshape(-1)
            assert np.all(native[:m]==0)
            if method=="raw_margin":
                rows=self.dataset.tensors[0][self.relevant_indices].numpy()
            else:
                rows=np.concatenate(self._observed_hidden)
                self._observed_hidden.clear()
                assert rows.shape==(len(native),256)
            ell=leverage(rows,m)
            values=ell.copy() if method=="hidden_only" else native*ell
            values[:m]=0.
            fallback=not np.any(values[m:]>0)
            if fallback:
                values=native
            values=values.astype(native.dtype,copy=False)
            trace.update(native_margin_sha256=sha(native),effective_weight_sha256=sha(values),
                         leverage_sha256=sha(ell),feature_dimension=rows.shape[1],
                         leverage_min=float(ell[m:].min()),leverage_mean=float(ell[m:].mean()),
                         leverage_max=float(ell[m:].max()),fallback=fallback)
            self._effective=torch.as_tensor(values,device=ordinary.device).reshape_as(ordinary)
            return self._effective
    return Effective


if __name__=="__main__":
    certify()
    print("Primal and dual Cholesky agree with direct inversion; analytic endpoints pass.")
