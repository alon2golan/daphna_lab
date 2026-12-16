"""Held-out training diagnostics on a single common labeled set per budget."""
import sys

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from evidence import HERE, inputs, cases, validation, centered, margin_weight, pilot
from vote_space import covariance_space


def auc(error, uncertainty):
    a = error.sum()
    b = len(error)-a
    assert a*b > 0
    return (rankdata(uncertainty)[error].sum()-a*(a+1)/2)/(a*b)


def audit(b):
    x, _, _, eligible, y, _, _, near, z, annotations = inputs(b)
    val, goal = validation(b, eligible)
    frozen = np.load(HERE/f'cv_pilot_{b}.npz')
    rows = []
    for rule in ('times', 'localvote', 'globalvote'):
        if rule == 'times':
            train, held = centered(x), pilot.unit(val-x.mean(axis=0, dtype=float).astype('f'))
        else:
            train, held = covariance_space(x, near if rule == 'localvote' else None, val)
        # Participation ratio of the training features. No test examples enter the moment.
        moment = (train.T @ train).astype(float)
        dim = np.trace(moment)**2 / (moment**2).sum()
        for c in cases(b):
            ids = frozen[c+'_scalar'][:1400]
            votes = np.maximum(0, train[ids] @ held.T).astype(float)**2
            sim = x[ids] @ val.T
            for n in (400, 800, 1400):
                labels = y[c][ids[:n]]
                nearest = labels[sim[:n].argmax(axis=0)]
                err = nearest != goal
                h = np.eye(z.shape[1])[labels].T
                totals = h @ votes[:n]
                squares = h @ (votes[:n]**2)
                vote = totals.argmax(axis=0)
                u = margin_weight(totals, squares)
                metrics = {rule: u}
                if rule == 'times':
                    metrics['conflict'] = np.where(vote != nearest, 1., u)
                for tag, score in metrics.items():
                    rows.append(dict(bank=b, method=tag, condition=c, budget=n, seed=0,
                        annotation_sha256=annotations[c][1], effective_dim=dim,
                        membership_key=pilot.membership(eligible[ids[:n]], labels),
                        vote_acc=100*np.mean(vote == goal), one_nn=100*np.mean(~err),
                        disagree=100*np.mean(vote != nearest), error_auc=auc(err, score),
                        mean_weight=np.mean(score)))
    out = pd.DataFrame(rows)
    assert out.groupby(['condition','budget']).membership_key.nunique().eq(1).all()
    out.to_csv(HERE/f'vote_diagnostic_{b}.csv', index=False, float_format='%.8f')
    print(out.query('condition=="clean"').groupby('method')[['effective_dim','vote_acc','one_nn','error_auc']].mean().round(3))


if __name__ == '__main__':
    for b in sys.argv[1:]:
        audit(b)
