"""Frozen spherical clustering of the eligible pool and smoothed cluster-share weights."""
import numpy as np


def spherical_kmeans(features, groups=100, seed=0, max_iterations=300):
    """Seed with k-means++, then alternate cosine assignments and unit means."""
    if not np.allclose(np.linalg.norm(features, axis=1), 1, atol=1e-5):
        raise ValueError('Expected unit-normalized features')
    rng = np.random.default_rng(seed)
    centers = np.empty((groups, features.shape[1]), dtype=np.float32)
    center = rng.integers(len(features))
    distances = np.full(len(features), np.inf)
    for i in range(groups):
        centers[i] = features[center]
        np.minimum(distances, np.maximum(0, 2-2*(features @ centers[i])), out=distances)
        distances[center] = 0
        if i+1 < groups:
            center = rng.choice(len(features), p=distances/distances.sum())
    previous = np.full(len(features), -1, dtype=int)
    for iteration in range(1, max_iterations+1):
        similarity = features @ centers.T
        assigned = similarity.argmax(axis=1)
        if np.array_equal(assigned, previous):
            return assigned, centers, iteration
        counts = np.bincount(assigned, minlength=groups)
        # Deterministically move a poorly represented example to any empty cluster.
        if np.any(counts==0):
            worst = np.argsort(similarity.max(axis=1), kind='stable')
            for empty in np.flatnonzero(counts==0):
                representative = next(r for r in worst if counts[assigned[r]]>1)
                counts[assigned[representative]] -= 1
                assigned[representative] = empty
                counts[empty] = 1
        order = np.argsort(assigned, kind='stable')
        starts = np.r_[0,np.cumsum(counts[:-1])]
        means = np.add.reduceat(features[order], starts, axis=0, dtype=np.float64)
        centers = (means/np.linalg.norm(means,axis=1,keepdims=True)).astype(np.float32)
        previous = assigned
    # Report a capped run with the final nearest-center assignments.
    return (features @ centers.T).argmax(axis=1), centers, max_iterations


def target_weights(assignments, acquired, method):
    counts = np.bincount(assignments)
    groups = len(counts)
    if not len(acquired):
        return np.ones(len(assignments))
    observed_share = (np.bincount(assignments[acquired], minlength=groups)+1) / (len(acquired)+groups)
    if method == 'partition_static':
        return (len(assignments)/(groups*counts))[assignments]
    if method == 'partition_population':
        desired_share = counts / len(assignments)
    elif method == 'partition_uniform':
        desired_share = np.full(groups, 1/groups)
    else:
        raise ValueError(method)
    return (desired_share / observed_share)[assignments]
