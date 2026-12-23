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
def test_typiclust_old_matches_dense(blocking):
    context = _context(n=180, labeled=5)
    result = Sampler().select("typiclust_old", context, 6, **blocking)
    assert result.selected_ids.tolist()[:6] == _dense_typiclust(context, 6)


def _official_typiclust(context, budget, max_clusters=500):
    """Transcription of avihu111/TypiClust deep-al/pycls/al/typiclust.py ``select_samples``.

    The same seeded k-means call as the sampler replaces the official unseeded one;
    exact squared L2 distances replace faiss ``IndexFlatL2`` (which returns squared L2).
    """
    from sklearn.cluster import KMeans, MiniBatchKMeans
    lset = context.rows(context.labeled_ids).numpy()
    uset = context.rows(context.candidate_ids).numpy()
    relevant = np.concatenate([lset, uset]).astype(int)
    features = context.features.numpy()[relevant].astype(np.float32)
    num_clusters = min(len(lset) + budget, max_clusters)
    if num_clusters <= 50:
        km = KMeans(n_clusters=num_clusters, n_init=10, random_state=int(context.seed))
    else:
        km = MiniBatchKMeans(n_clusters=num_clusters, batch_size=5000, n_init=3, random_state=int(context.seed))
    labels = km.fit_predict(features)
    existing = np.arange(len(lset))
    cluster_ids, cluster_sizes = np.unique(labels, return_counts=True)
    counts = np.bincount(labels[existing], minlength=len(cluster_ids))
    # Official: a DataFrame filtered on cluster_size > 5, then sort_values(["existing_count",
    # "neg_cluster_size"]), a stable lexsort; Python's stable sorted gives the same order.
    rows = [(int(c), int(s), int(e)) for c, s, e in zip(cluster_ids, cluster_sizes, counts[cluster_ids]) if s > 5]
    order = [c for c, _, _ in sorted(rows, key=lambda r: (r[2], -r[1]))]
    labels = labels.copy()
    labels[existing] = -1
    selected = []
    for i in range(budget):
        cluster = order[i % len(order)]
        indices = (labels == cluster).nonzero()[0]
        feats = features[indices]
        k = min(20, len(indices) // 2)
        d = ((feats[:, None, :] - feats[None, :, :]) ** 2).sum(-1)
        np.fill_diagonal(d, np.inf)
        mean = np.sort(d, axis=1)[:, :k].mean(axis=1) if k else np.full(len(indices), np.nan)
        idx = indices[(1 / (mean + 1e-5)).argmax()]
        selected.append(idx)
        labels[idx] = -1
    return [int(context.candidate_ids[i - len(lset)]) for i in selected]


@pytest.mark.parametrize("labeled", [0, 12])
@pytest.mark.parametrize("budget", [6, 40])
@pytest.mark.parametrize("blocking", BLOCKINGS[:3])
def test_typiclust_matches_official_code(labeled, budget, blocking):
    context = _context(n=400, labeled=labeled, seed=1)
    result = Sampler().select("typiclust", context, budget, **blocking)
    assert result.selected_ids.tolist() == _official_typiclust(context, budget)
    assert result.metadata["num_clusters"] == labeled + budget


def test_typiclust_max_clusters_wraps_round_robin():
    context = _context(n=400, labeled=12, seed=2)
    result = Sampler().select("typiclust", context, 30, typiclust_max_clusters=10)
    assert result.metadata["num_clusters"] == 10
    assert result.selected_ids.tolist() == _official_typiclust(context, 30, max_clusters=10)
    assert len(set(result.selected_ids.tolist())) == 30


def test_typiclust_prefers_uncovered_clusters():
    """Two blobs, one fully labeled: every new pick comes from the unlabeled blob."""
    generator = torch.Generator().manual_seed(0)
    blob_a = torch.randn(60, 4, generator=generator) * 0.05 + torch.tensor([1.0, 0, 0, 0])
    blob_b = torch.randn(60, 4, generator=generator) * 0.05 + torch.tensor([0, 1.0, 0, 0])
    features = torch.cat([blob_a, blob_b])
    context = AcquisitionContext(pool_ids=torch.arange(120), labeled_ids=torch.tensor([0]),
                                 candidate_ids=torch.arange(1, 120), features=features, seed=0)
    result = Sampler().select("typiclust", context, 1)
    assert result.selected_ids.tolist()[0] >= 60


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


def _brute_force_purity_delta(features, num_classes, alpha=0.95, step=0.01):
    """Yehuda et al. (2022) Sec. 3.2, directly: largest grid delta with >= alpha pure balls."""
    from sklearn.cluster import KMeans
    pseudo = KMeans(n_clusters=num_classes, n_init=10, random_state=0).fit_predict(features.numpy().astype(np.float32))
    distances = squared_euclidean(features, features).sqrt().numpy()
    best = step
    for delta in np.arange(1, int(np.ceil(2.0 / step)) + 2) * step:
        pure = [len(set(pseudo[distances[i] <= delta])) == 1 for i in range(len(features))]
        if np.mean(pure) >= alpha:
            best = delta
    return round(float(best), 10)


@pytest.mark.parametrize("block_size", [4096, 7])
def test_purity_tuned_delta_matches_paper_rule(block_size):
    from audio_embeddings.acquisition.sampler import purity_tuned_delta
    context = _context(n=150, d=6, seed=4)
    delta, metadata = purity_tuned_delta(context.features, 4, block_size=block_size)
    assert delta == _brute_force_purity_delta(context.features, 4)
    assert metadata["delta_mode"] == "purity_tuned" and metadata["delta_purity"] >= 0.95


def test_probcover_tune_delta_uses_pool_rows_and_tuned_radius():
    from audio_embeddings.acquisition.sampler import purity_tuned_delta
    context = _context(n=150, d=6, labeled=10, seed=4, extra_rows=40)  # 40 rows outside the pool
    tuned = Sampler().select("probcover", context, 8, delta=99.0, tune_delta=True)
    pool_rows = context.rows(torch.cat([context.labeled_ids, context.candidate_ids]))
    expected_delta, _ = purity_tuned_delta(context.features[pool_rows], 4)
    assert tuned.metadata["delta"] == expected_delta
    assert tuned.metadata["delta_selection_row_count"] == 150
    configured = Sampler().select("probcover", context, 8, delta=expected_delta)
    assert tuned.selected_ids.tolist() == configured.selected_ids.tolist()


def test_blocks_never_end_with_a_single_row():
    from audio_embeddings.acquisition.sampler import _blocks
    assert _blocks(9, 4) == [(0, 4), (4, 9)]
    assert _blocks(8, 4) == [(0, 4), (4, 8)]
    assert _blocks(1, 4) == [(0, 1)]
    assert _blocks(10, 4) == [(0, 4), (4, 8), (8, 10)]


def test_invalid_block_size():
    with pytest.raises(ValueError, match="block_size"):
        Sampler().select("core_set", _context(), 3, block_size=0)
