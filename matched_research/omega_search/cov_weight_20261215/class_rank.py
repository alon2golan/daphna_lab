"""One multiplier on the usual calibrated-margin selection rule."""
import sys
import numpy as np
import resolved
from evidence import centered

RULES = ['margin_rank','rank_only']


def ranks(features, known, labels, leader):
    out = np.ones(len(features), dtype=float)
    assert labels.shape == known.shape and out.shape == leader.shape
    for c in np.unique(labels):
        group = known[labels == c]
        n = len(group)
        if n < 2:
            continue
        targets = np.flatnonzero(leader == c)
        if not len(targets):
            continue
        f = features[group]
        others = f.sum(axis=0) - f
        own = np.einsum('ij,ij->i', f, others)
        # A class member is as close as the query if its score on the rest is higher.
        comp = features[targets] @ others.T <= own[None, :] + 1.e-11
        out[targets] = (1+comp.sum(axis=1))/(1+n)
    return out


class ClassProbe(resolved.Probe):
    def predict(self, ids):
        info = super().predict(ids)
        self.predictions = info[1]
        return info

    def weights(self, method, ids):
        u = super().weights('calibrated', ids)
        if method == 'calibrated':
            return u
        assert method in RULES
        if not hasattr(self, 'features'):
            x = centered(self.x).astype(float)
            self.features = x/np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1.e-20)
            np.testing.assert_allclose(np.linalg.norm(self.features, axis=1),1.,atol=1.e-10)
        r = ranks(self.features, ids, self.observed, self.predictions)
        w = r*u if method == 'margin_rank' else r
        self.rows[-1].update(mean_rank=r.mean(), full_weight=np.mean(r==1), mean_multiplier=w.mean())
        return w


def history(b,c,m):
    return resolved.history(b,c,m,'class_rank')


def lock():
    resolved.lock('class_rank', RULES)


if __name__=='__main__':
    if sys.argv[1]=='lock':
        lock()
    else:
        methods=sys.argv[3:] or ['calibrated', *RULES]
        assert set(methods).issubset(['calibrated', *RULES])
        resolved.generate(sys.argv[1],sys.argv[2],methods,'class_rank',probe_class=ClassProbe)
