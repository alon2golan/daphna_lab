"""Compare geometry while holding every retained noisy label fixed."""
import numpy as np

from geometry import transform
from score import unit


def feature_banks(train, test, neighbors):
    mu = train.mean(axis=0)
    z, v = unit(train), unit(test)
    center = z.mean(axis=0, dtype=np.float64)
    banks = {"simple": (unit(train-mu), unit(test-mu)),
             "plain": (unit(z-center).astype(np.float32), unit(v-center).astype(np.float32))}
    for key, graph in (("global", None), ("local", neighbors)):
        support, heldout = transform(z, v, graph)
        banks[key] = (unit(support-center).astype(np.float32), unit(heldout-center).astype(np.float32))
    # Hellinger map for nonnegative BYOL activations. Its dot product is
    # the Bhattacharyya affinity between L1-normalized activation profiles.
    u, w = unit(np.sqrt(train)), unit(np.sqrt(test))
    center = u.mean(axis=0, dtype=np.float64)
    banks["root"] = (unit(u-center).astype(np.float32), unit(w-center).astype(np.float32))
    for key, graph in (("root_global", None), ("root_local", neighbors)):
        support, heldout = transform(u, w, graph)
        banks[key] = (unit(support-center).astype(np.float32), unit(heldout-center).astype(np.float32))
    return banks


def predict(train, test, ids, labels, euclidean=False):
    classes, inverse = np.unique(labels, return_inverse=True)
    sums = np.zeros((len(classes), train.shape[1]), dtype=np.float64)
    np.add.at(sums, inverse, train[ids])
    if euclidean:
        means = sums / np.bincount(inverse)[:, None]
        scores = 2*(test @ means.T) - (means**2).sum(axis=1)
    else:
        scores = test @ unit(sums).T
    return classes[scores.argmax(axis=1)]
