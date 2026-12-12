"""Shared prototype prior definition for both data sources."""
import numpy as np
from scipy.special import softmax
import torch
import torch.nn.functional as F


def extend(solved, test_ids, test_weights):
    probs = F.normalize(torch.clamp_min(solved, 0), p=1, dim=1)
    return torch.cat([(probs[i] * w[:, :, None]).sum(1) for i, w in
                      zip(test_ids.split(256), test_weights.split(256))])


def prototype_probabilities(train, test, ids, counts, inverse):
    sums = np.zeros((len(counts), train.shape[1]), dtype=np.float64)
    np.add.at(sums, inverse, train[ids])
    directions = sums / np.linalg.norm(sums, axis=1, keepdims=True)
    scale = np.sqrt(directions.shape[1])
    query_scores = test @ directions.T
    train_probs = softmax((train @ directions.T) * scale, axis=1).astype(np.float32)
    test_probs = softmax(query_scores * scale, axis=1).astype(np.float32)
    return torch.from_numpy(train_probs), torch.from_numpy(test_probs), query_scores.argmax(axis=1)


def shrink(seed, prior, counts):
    return (counts * seed + prior) / (counts + 1)
