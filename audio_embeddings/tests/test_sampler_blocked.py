"""Blocked/sparse geometric samplers select exactly what the old dense code selected.

The ``_dense_*`` functions are verbatim copies of the pre-blocking
implementations and serve as the reference.
"""
from __future__ import annotations

import sys
import types

import numpy as np
import pytest
import torch

from audio_embeddings.acquisition import AcquisitionContext, Sampler
from audio_embeddings.acquisition.numeric import rbf_kernel, squared_euclidean


def _context(n=240, d=12, labeled=0, seed=0, extra_rows=0):
    generator = torch.Generator().manual_seed(seed)
    features = torch.nn.functional.normalize(torch.randn(n + extra_rows, d, generator=generator), dim=1)
    order = torch.randperm(n, generator=generator)
    return AcquisitionContext(pool_ids=torch.arange(n + extra_rows), labeled_ids=order[:labeled],
                              candidate_ids=torch.sort(order[labeled:]).values, features=features,
                              seed=seed, metadata={"num_classes": 4})


# --- reference (old dense) implementations ---------------------------------------

def _dense_core_set(context, budget):
    candidate_rows = context.rows(context.candidate_ids)
    labeled_rows = context.rows(context.labeled_ids)
    candidates = context.features[candidate_rows]
    if len(labeled_rows):
        nearest = squared_euclidean(candidates, context.features[labeled_rows]).min(dim=1).values
    else:
        generator = torch.Generator(device=context.candidate_ids.device)
        generator.manual_seed(int(context.seed))
        first = int(torch.randint(len(candidates), (1,), generator=generator, device=context.candidate_ids.device))
        nearest = squared_euclidean(candidates, candidates[first:first + 1]).squeeze(1)
        nearest[first] = -1
    selected = []
    for step in range(budget):
        pos = first if (not len(labeled_rows) and step == 0) else int(torch.argmax(nearest))
        selected.append(int(context.candidate_ids[pos]))
        nearest = torch.minimum(nearest, squared_euclidean(candidates, candidates[pos:pos + 1]).squeeze(1))
        nearest[pos] = -float("inf")
    return selected


def _dense_probcover(context, budget, delta):
    candidate_rows = context.rows(context.candidate_ids)
    labeled_rows = context.rows(context.labeled_ids)
    candidates = context.features[candidate_rows]
    covered = torch.zeros(len(candidates), dtype=torch.bool)
    if len(labeled_rows):
        covered = (squared_euclidean(candidates, context.features[labeled_rows]) <= delta ** 2).any(dim=1)
    distances = squared_euclidean(candidates, candidates)
    selected, scores = [], []
    chosen = torch.zeros(len(candidates), dtype=torch.bool)
    for _ in range(budget):
        gains = ((distances <= delta ** 2) & ~covered.unsqueeze(0)).sum(dim=1)
        gains[chosen] = -1
        pos = int(torch.argmax(gains))
        selected.append(int(context.candidate_ids[pos]))
        scores.append(float(gains[pos]))
        covered |= distances[pos] <= delta ** 2
        chosen[pos] = True
    return selected, scores


def _dense_max_herding(context, budget, sigma):
    candidate_rows = context.rows(context.candidate_ids)
    labeled_rows = context.rows(context.labeled_ids)
    candidates = context.features[candidate_rows]
    kernel = rbf_kernel(candidates, candidates, sigma)
    if len(labeled_rows):
        covered = rbf_kernel(context.features[labeled_rows], candidates, sigma).max(dim=0).values
    else:
        covered = torch.zeros(len(candidates))
    chosen = torch.zeros(len(candidates), dtype=torch.bool)
    selected, scores = [], []
    for _ in range(budget):
        gains = (kernel - covered.unsqueeze(0)).clamp_min(0).mean(dim=1)
        gains[chosen] = -1
        pos = int(torch.argmax(gains))
        selected.append(int(context.candidate_ids[pos]))
        scores.append(float(gains[pos]))
        covered = torch.maximum(covered, kernel[pos])
        chosen[pos] = True
    return selected, scores


def _dense_typiclust(context, budget):
    from sklearn.cluster import KMeans
    candidates = context.features[context.rows(context.candidate_ids)]
    clusters = KMeans(n_clusters=budget, random_state=int(context.seed), n_init=10).fit_predict(candidates.numpy())
    selected = []
    for cluster_id in sorted(set(int(v) for v in clusters)):
        positions = torch.where(torch.as_tensor(clusters) == cluster_id)[0]
        members = candidates[positions]
        if len(positions) == 1:
            local = 0
        else:
            distances = squared_euclidean(members, members).sqrt()
            distances.fill_diagonal_(float("inf"))
            k = min(20, len(members) - 1)
            local = int(torch.argmin(distances.topk(k, largest=False).values.mean(dim=1)))
        selected.append(int(context.candidate_ids[positions[local]]))
    return selected


# --- equivalence ----------------------------------------------------------------

# 4096: one block (the default for small pools); 64/7: several blocks, including a
# 239 % 7 == 1 style remainder that _blocks merges into the previous block.
BLOCKINGS = [dict(block_size=4096), dict(block_size=64), dict(block_size=7), dict(block_size=2)]


@pytest.mark.parametrize("labeled", [0, 9])
@pytest.mark.parametrize("blocking", BLOCKINGS)
def test_core_set_matches_dense(labeled, blocking):
    context = _context(labeled=labeled)
    result = Sampler().select("core_set", context, 25, **blocking)
    assert result.selected_ids.tolist() == _dense_core_set(context, 25)


@pytest.mark.parametrize("labeled", [0, 9])
@pytest.mark.parametrize("delta", [0.6, 0.9, 1.2])
@pytest.mark.parametrize("blocking", BLOCKINGS)
def test_probcover_matches_dense(labeled, delta, blocking):
    context = _context(labeled=labeled)
    result = Sampler().select("probcover", context, 30, delta=delta, **blocking)
    selected, scores = _dense_probcover(context, 30, delta)
    assert result.selected_ids.tolist() == selected
    assert result.scores.tolist() == scores
    assert result.metadata["graph_edges"] > 0


@pytest.mark.parametrize("labeled", [0, 9])
@pytest.mark.parametrize("kernel_memory_gb", [8.0, 0.0])  # dense kernel / per-step block recomputation
@pytest.mark.parametrize("blocking", BLOCKINGS)
def test_max_herding_matches_dense(labeled, kernel_memory_gb, blocking):
    context = _context(labeled=labeled)
    result = Sampler().select("max_herding", context, 20, sigma=0.4,
                              kernel_memory_gb=kernel_memory_gb, **blocking)
    selected, scores = _dense_max_herding(context, 20, 0.4)
    assert result.selected_ids.tolist() == selected
    assert result.scores.tolist() == scores
    assert result.metadata["dense_kernel"] is (kernel_memory_gb > 0)


@pytest.mark.parametrize("blocking", BLOCKINGS)
def test_typiclust_matches_dense(blocking):
    context = _context(n=180, labeled=5)
    result = Sampler().select("typiclust", context, 6, **blocking)
    assert result.selected_ids.tolist()[:6] == _dense_typiclust(context, 6)


def test_probcover_matches_dense_on_larger_pool():
    context = _context(n=1500, d=24, labeled=40, seed=3)
    result = Sampler().select("probcover", context, 60, delta=1.0, block_size=256)
    assert result.selected_ids.tolist() == _dense_probcover(context, 60, 1.0)[0]


def test_auto_delta_uses_pool_rows_only(monkeypatch):
    """Non-pool feature rows (e.g. the test fold) never reach the delta heuristic."""
    seen = {}

    def fake_select_delta(features, num_classes, **_):
        seen["rows"] = features.shape[0]
        return 0.9

    module = types.ModuleType("deep_al.pycls.datasets.utils.select_delta")
    module.select_delta = fake_select_delta
    monkeypatch.setitem(sys.modules, "deep_al.pycls.datasets.utils.select_delta", module)
    context = _context(n=120, labeled=10, extra_rows=50)  # 50 rows that are neither labeled nor candidates
    result = Sampler().select("probcover", context, 5, delta=None)
    assert seen["rows"] == 120
    assert result.metadata["delta_mode"] == "automatic"
    assert result.metadata["delta_selection_row_count"] == 120


def test_blocks_never_end_with_a_single_row():
    from audio_embeddings.acquisition.sampler import _blocks
    assert _blocks(9, 4) == [(0, 4), (4, 9)]
    assert _blocks(8, 4) == [(0, 4), (4, 8)]
    assert _blocks(1, 4) == [(0, 1)]
    assert _blocks(10, 4) == [(0, 4), (4, 8), (8, 10)]


def test_invalid_block_size():
    with pytest.raises(ValueError, match="block_size"):
        Sampler().select("core_set", _context(), 3, block_size=0)
