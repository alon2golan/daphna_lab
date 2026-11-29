"""Change only the annotations supplied to each existing broadcast view."""
import numpy as np


def split_views(core, graph, labeled, observed, classes):
    # Each acquisition batch contributes equally to both views. Appending a batch
    # preserves all earlier assignments and the original order within each view.
    if len(labeled) % 100 or len(labeled) == 0:
        raise ValueError("Expected one or more complete purchase batches")
    left = np.zeros(len(labeled), dtype=bool)
    rng = np.random.default_rng(20261129)
    for start in range(0, len(labeled), 100):
        left[start + rng.permutation(100)[:50]] = True
    hard, hard_log = core.propagate(graph, labeled[left], observed[left], classes, 3, "observed")
    soft, soft_log = core.propagate(graph, labeled[~left], observed[~left], classes, 3, "soft")
    return hard, soft, hard_log, soft_log
