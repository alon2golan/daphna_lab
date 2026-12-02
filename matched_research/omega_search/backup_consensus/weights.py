"""Target weights from two disjoint sets of nearest acquired backup labels."""
import numpy as np


def nearest_class_distribution(labels, classes):
    """Exact nearest-draw distribution for n draws from n ranked backups."""
    size, width = labels.shape
    survival = (np.arange(size, -1, -1, dtype=float) / size) ** size
    rank_mass = -np.diff(survival)
    bins = labels + classes * np.arange(width)
    mass = np.bincount(bins.ravel(), weights=np.repeat(rank_mass, width),
                       minlength=width * classes)
    return mass.reshape(width, classes)


def target_weights(matrix, labeled, observed, method):
    if method not in ("backup_consensus", "backup_plurality"):
        raise ValueError(f"Unknown weight {method}")
    observed = np.asarray(observed, dtype=int)
    if len(labeled) != len(observed):
        raise ValueError("Each purchased image must have one observed label")
    omega = np.ones(matrix.shape[0])
    if len(labeled) < 3:
        return omega
    classes = int(observed.max()) + 1
    scores = matrix[labeled]
    for start in range(0, len(omega), 512):
        group = slice(start, start + 512)
        order = np.argsort(-scores[:, group], axis=0, kind="stable")
        labels = observed[order]
        a = nearest_class_distribution(labels[1::2], classes)
        b = nearest_class_distribution(labels[2::2], classes)
        col = np.arange(labels.shape[1])
        if method == "backup_consensus":
            a[col, labels[0]] = 0
            bonus = (a * b).sum(axis=1)
        else:
            bonus = (1 - a[col, labels[0]]) * (1 - b[col, labels[0]])
        omega[group] += np.clip(bonus, 0, 1)
    return omega
