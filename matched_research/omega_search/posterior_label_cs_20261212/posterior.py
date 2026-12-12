"""Replace only the observed-label evidence in a frozen prototype and C&S pipeline."""
from types import FunctionType, SimpleNamespace

import numpy as np
from scipy.optimize import brentq
from scipy.special import softmax
import torch


def normalize(rows):
    norms = np.linalg.norm(rows, axis=1, keepdims=True)
    return np.divide(rows, norms, out=np.zeros_like(rows), where=norms > 0)


def flip_probability(observed_prob, classes):
    if not len(observed_prob):
        return 0.
    q = np.clip(np.asarray(observed_prob, dtype=float), 1e-30, 1.)
    slope = (1 - q)/(classes - 1) - q
    def gradient(e):
        return np.sum(slope / ((1-e)*q + e*(1-q)/(classes-1)))
    upper = (classes-1)/classes
    if gradient(0.) <= 1e-12:
        return 0.
    if gradient(upper) >= 0:
        return upper
    return brentq(gradient, 0., upper)


def label_evidence(rows, inv, class_count):
    rows = np.asarray(rows, dtype=np.float64)
    k = int(np.max(inv)) + 1
    hard = np.eye(k)[inv]
    counts = hard.sum(0)
    sums = hard.T @ rows
    directions = normalize(sums)
    use = np.flatnonzero(counts[inv] > 1)
    adjusted = hard.copy()
    uniform = hard.copy()
    rate = 0.
    if len(use) and k > 1:
        labels = inv[use]
        local = rows[use]
        logits = local @ directions.T
        z = normalize(sums[labels]-local)
        logits[np.arange(len(use)), labels] = np.einsum('ij,ij->i',local,z)
        q = softmax(logits*np.sqrt(rows.shape[1]), axis=1)
        target_rows = (np.arange(len(use)), labels)
        rate = flip_probability(q[target_rows], class_count)
        if rate > 0:
            post = q * (rate/(class_count-1))
            post[target_rows] = q[target_rows]*(1-rate)
            post /= post.sum(1,keepdims=True)
            retained = post[target_rows].mean()
            adjusted[use] = post
            uniform[use] = (1-retained)/(k-1)
            uniform[use,labels] = retained
    np.testing.assert_allclose(adjusted.sum(1), 1., atol=1e-10)
    np.testing.assert_allclose(uniform.sum(1), 1., atol=1e-10)
    return hard, adjusted, uniform, rate, len(use)


def class_probabilities(train, ids, evidence):
    directions = normalize(evidence.T @ np.asarray(train[ids], dtype=np.float64))
    return torch.from_numpy(softmax((train @ directions.T)*np.sqrt(train.shape[1]),axis=1).astype(np.float32))


def soft_author(parent):
    # The authors' diffusion iterations, correction scaling and clamps remain byte-for-byte identical.
    def residual(labels, model_out, label_idx):
        result = torch.zeros_like(model_out)
        result[label_idx] = labels[label_idx] - model_out[label_idx]
        return result
    def outcome(labels, model_out, label_idx):
        result = model_out.clone()
        result[label_idx] = labels[label_idx]
        return result
    namespace = dict(parent.__globals__,pre_residual_correlation=residual,pre_outcome_correlation=outcome)
    return FunctionType(parent.__code__,namespace,parent.__name__,parent.__defaults__)


def predict(fn, base, ids, evidence, column, symmetric, device):
    index = torch.from_numpy(ids)
    if evidence.ndim == 1:
        labels = torch.zeros((len(base),1),dtype=torch.long)
        labels[index,0] = torch.from_numpy(evidence)
    else:
        labels = torch.zeros_like(base)
        labels[index] = torch.tensor(evidence,dtype=base.dtype)
    split = dict(train=index,valid=torch.empty(0,dtype=torch.long),test=torch.empty(0,dtype=torch.long))
    _, smoothed = fn(SimpleNamespace(y=labels),base,split,column,.87,50,symmetric,.81,50,
                     train_only=True,device=device,display=False)
    return smoothed
