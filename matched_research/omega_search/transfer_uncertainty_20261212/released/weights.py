"""Expected top-class-error reduction under the most favorable coupling of two posteriors."""
import hashlib
import inspect
import textwrap

import numpy as np


def sha(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def weights(p, neighborhoods, ids, mode):
    if mode == 'point_conf':
        return 1 - p[ids].max(1)
    if mode not in {'neighbor_conf', 'transfer_tv'}:
        raise ValueError(mode)
    out = np.empty(len(ids), np.float32)
    for lo in range(0, len(ids), 512):
        j = ids[lo:lo+512]
        neighbors = p[neighborhoods[j]]
        unexplained = 1 - neighbors.max(2)
        if mode == 'transfer_tv':
            total_variation = .5 * np.abs(neighbors - p[j, None]).sum(2)
            unexplained = np.maximum(0, unexplained - total_variation)
        out[lo:lo+len(j)] = unexplained.mean(1)
    return out


def selfcheck():
    p = np.array([[.6,.4],[.5,.5],[1.,0.],[0.,1.]], np.float32)
    ns = np.array([[1,2],[0,3],[0,3],[1,2]])
    j = np.arange(len(p))
    actual = weights(p,ns,j,'transfer_tv')
    brute = [np.mean([max(0, sum(min(a,b) for a,b in zip(p[t],p[i])) - max(p[t])) for t in ns[i]]) for i in j]
    np.testing.assert_allclose(actual, brute, atol=1e-7)
    np.testing.assert_allclose(actual[0],.2,atol=1e-7)
    assert (actual <= weights(p,ns,j,'neighbor_conf')+1e-7).all() and (actual >= 0).all()
    np.testing.assert_allclose(weights(p,ns,j,'point_conf'),[.4,.5,0,0],atol=1e-7)


def selector(base, mode, trace, neighborhoods):
    import torch
    if mode == 'paired_margin':
        return base
    if mode not in {'point_conf','neighbor_conf','transfer_tv','identity_probe'}:
        raise ValueError(mode)
    source = textwrap.dedent(inspect.getsource(base.select_samples))
    old = 'uncertainties = orig_uncertainties\n'
    assert source.count(old) == 1
    source = source.replace(old, 'uncertainties = self.apply_weight(orig_uncertainties, logit_total)\n')
    namespace = {}
    exec(compile(source, inspect.getsourcefile(base.select_samples), 'exec'), base.select_samples.__globals__, namespace)
    changed = namespace['select_samples']

    class TransferWeight(base):
        def select_samples(self):
            return changed(self) if len(self.lSet) else base.select_samples(self)

        def apply_weight(self, ordinary, calibrated_logits):
            if mode == 'identity_probe':
                return ordinary
            if hasattr(self,'_frozen_weight'):
                return self._frozen_weight
            relevant = self.relevant_indices
            native = ordinary.detach().cpu().numpy().ravel()
            published = torch.softmax(calibrated_logits,dim=1).detach().cpu().numpy()
            n = len(self.lSet)
            assert native.shape == (len(relevant),) and (native[:n]==0).all()
            top = np.partition(published[n:],-2,axis=1)[:,-2:]
            np.testing.assert_allclose(1-(top.max(1)-top.min(1)),native[n:],atol=2e-6,rtol=1e-5)
            pool_size = len(self.dataset)
            assert neighborhoods.shape == (pool_size,13)
            p = np.empty((pool_size,published.shape[1]),np.float32)
            p[relevant] = published
            missing = np.flatnonzero(~np.isin(np.arange(pool_size),relevant))
            # For sampled targets use the exact probabilities the authors already computed.
            # Outside that subset do the same deterministic evaluation, without exposing labels.
            with torch.inference_mode():
                for lo in range(0,len(missing),128):
                    ix = missing[lo:lo+128]
                    x = self.dataset.tensors[0][ix].to(self.device)
                    placeholder = torch.zeros(len(ix),dtype=torch.long,device=self.device)
                    logits = self.clf_model(x,placeholder)['preds']/self.cfg.ACTIVE_LEARNING.TEMP
                    p[ix] = torch.softmax(logits,dim=1).cpu().numpy()
            np.testing.assert_allclose(p.sum(1),1,atol=4e-6,rtol=0)
            assert np.isfinite(p).all() and p.min()>=0 and p.max()<=1
            val = weights(p,neighborhoods,relevant,mode); val[:n] = 0
            fallback = not np.any(val[n:]>0)
            if fallback: val[n:] = 1.
            assert np.isfinite(val).all() and val.min()>=0 and val.max()<=1
            trace.update(native_margin_sha256=sha(native),effective_weight_sha256=sha(val),
                full_posterior_sha256=sha(p),posterior_rows=pool_size,additional_posterior_rows=len(missing),
                weight_mean=float(val[n:].mean()),weight_min=float(val[n:].min()),weight_max=float(val[n:].max()),fallback=fallback,zero_weight_policy='unit_unlabeled')
            self._frozen_weight=torch.as_tensor(val,device=ordinary.device).reshape_as(ordinary)
            return self._frozen_weight
    return TransferWeight


if __name__ == '__main__':
    selfcheck()
