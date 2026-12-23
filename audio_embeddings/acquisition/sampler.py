from __future__ import annotations

import math
import time

import torch

from .base import AcquisitionContext, QueryResult
from .numeric import rbf_kernel, squared_euclidean
from ..task import Task

DEFAULT_BLOCK_SIZE = 4096
DEFAULT_KERNEL_MEMORY_GB = 8.0
# TypiClust constants of the official implementation (avihu111/TypiClust,
# deep-al/pycls/al/typiclust.py): MAX_NUM_CLUSTERS, MIN_CLUSTER_SIZE, K_NN.
TYPICLUST_MAX_CLUSTERS = 500
TYPICLUST_MIN_CLUSTER_SIZE = 5
TYPICLUST_K_NN = 20


def _blocks(rows: int, block_size: int) -> list[tuple[int, int]]:
    """``(start, end)`` row ranges covering ``rows`` rows.

    A trailing one-row block is merged into the previous block: a single-row
    distance product takes a different BLAS path (gemv) whose rounding can
    differ from the multi-row path, so avoiding it keeps blocked results
    bit-identical to the dense computation.
    """
    ranges = [(start, min(start + block_size, rows)) for start in range(0, rows, block_size)]
    if len(ranges) > 1 and ranges[-1][1] - ranges[-1][0] == 1 and block_size > 1:
        ranges[-2:] = [(ranges[-2][0], rows)]
    return ranges


def _block_containing(position: int, rows: int, block_size: int) -> tuple[int, int]:
    return next((start, end) for start, end in _blocks(rows, block_size) if start <= position < end)


PROBCOVER_PURITY_THRESHOLD = 0.95  # alpha of Yehuda et al. (2022), Sec. 3.2
PROBCOVER_DELTA_GRID_STEP = 0.01   # the paper gives no grid; delta is searched on this step


def purity_tuned_delta(features: torch.Tensor, num_classes: int, block_size: int = DEFAULT_BLOCK_SIZE,
                       alpha: float = PROBCOVER_PURITY_THRESHOLD,
                       step: float = PROBCOVER_DELTA_GRID_STEP) -> tuple[float, dict]:
    """ProbCover's delta heuristic (Yehuda et al., NeurIPS 2022, Sec. 3.2).

    k-means with k = number of classes gives pseudo-labels. A ball
    B_delta(x) = {x': ||x - x'|| <= delta} is pure when every point in it shares
    x's pseudo-label, and purity(delta) is the fraction of pure balls. The
    returned delta is the largest grid value with purity(delta) >= alpha (0.95).
    B_delta(x) is pure iff d_min(x) > delta, where d_min(x) is the distance from
    x to the nearest differently labeled point. k-means uses a fixed seed, so a
    fixed pool always gives the same delta.
    """
    import numpy as np
    from sklearn.cluster import KMeans

    features = features.float()
    pseudo = torch.as_tensor(KMeans(n_clusters=int(num_classes), n_init=10, random_state=0)
                             .fit_predict(features.detach().cpu().numpy().astype(np.float32)))
    dmin = torch.cat([squared_euclidean(features[start:end], features)
                      .masked_fill(pseudo[start:end].unsqueeze(1) == pseudo.unsqueeze(0), float("inf"))
                      .min(dim=1).values for start, end in _blocks(len(features), block_size)]).sqrt()
    finite = dmin[torch.isfinite(dmin)]
    upper = float(finite.max()) if len(finite) else 2.0
    grid = torch.arange(1, int(math.ceil(upper / step)) + 2, dtype=torch.float64) * step
    purity = (dmin.double().unsqueeze(0) > grid.unsqueeze(1)).double().mean(dim=1)
    eligible = torch.nonzero(purity >= alpha).flatten()
    index = int(eligible.max()) if len(eligible) else 0
    delta = round(float(grid[index]), 10)
    return delta, {"delta_mode": "purity_tuned", "delta_heuristic": "Yehuda et al. 2022 Sec. 3.2: "
                   "largest delta with purity >= alpha, k-means pseudo-labels (k = classes)",
                   "delta_purity_alpha": alpha, "delta_purity": float(purity[index]),
                   "delta_grid_step": step, "delta_num_classes": int(num_classes),
                   "delta_selection_rows": "pool (labeled + candidates)",
                   "delta_selection_row_count": int(len(features)),
                   "delta_purity_met": bool(len(eligible))}


class Sampler:
    """Select unique global IDs from the unlabeled candidates.

    accepts legacy config aliases; direct methods are available when a caller
    wants to invoke one algorithm explicitly.
    """

    _ALIASES = {
        "random": "random", "uncertainty": "least_confidence",
        "least_confidence": "least_confidence", "min_margin": "margin", "margin": "margin",
        "max_entropy": "entropy", "entropy": "entropy", "bald": "bald",
        "core_set": "core_set", "kcenter": "core_set", "k_center": "core_set",
        "probcover": "probcover", "max_herding": "max_herding",
        "maxherding": "max_herding", "typiclust": "typiclust", "typiclust_old": "typiclust_old",
        "cls_al": "cls_al"
    }

    @staticmethod
    def _validate_budget(context: AcquisitionContext, budget: int) -> int:
        if isinstance(budget, bool) or not isinstance(budget, int) or budget <= 0:
            raise ValueError("Budget must be a positive integer")
        if budget > len(context.candidate_ids):
            raise ValueError("Budget cannot exceed the number of candidates")
        return budget


    def select(self, method: str, context: AcquisitionContext,
               budget: int, delta: float | None = None, sigma: float | None = None,
               block_size: int = DEFAULT_BLOCK_SIZE,
               kernel_memory_gb: float = DEFAULT_KERNEL_MEMORY_GB,
               typiclust_max_clusters: int = TYPICLUST_MAX_CLUSTERS,
               tune_delta: bool = False) -> QueryResult:
        """Dispatch to one strategy.

        ``block_size`` bounds the rows of every N x N distance computation;
        ``kernel_memory_gb`` caps the dense float32 MaxHerding kernel. Pools of
        at most ``block_size`` rows are computed in a single block.
        ``typiclust_max_clusters`` caps TypiClust's k-means cluster count.
        """
        if int(block_size) < 1:
            raise ValueError("block_size must be a positive integer")
        block_size = int(block_size)
        refined_key = method.lower().replace("-", "_")
        matched_method = self._ALIASES.get(refined_key)
        if matched_method is None:
            raise ValueError(f"Unknown acquisition method {method}; choose one of {sorted(self._ALIASES)}")
        if matched_method == "random":
            return self.random(context, budget)
        if matched_method == "least_confidence":
            return self.least_confidence(context, budget)
        if matched_method == "margin":
            return self.margin(context, budget)
        if matched_method == "entropy":
            return self.entropy(context, budget)
        if matched_method == "bald":
            return self.bald(context, budget)
        if matched_method == "cls_al":
            return self.cls_al(context, budget)
        if matched_method == "core_set":
            return self.core_set(context, budget, block_size=block_size)
        if matched_method == "probcover":
            return self.probcover(context, budget, delta, block_size=block_size, tune_delta=tune_delta)
        if matched_method == "max_herding":
            return self.max_herding(context, budget, sigma=sigma, block_size=block_size,
                                    kernel_memory_gb=kernel_memory_gb)
        if matched_method == "typiclust_old":
            return self.typiclust_old(context, budget, block_size=block_size)
        return self.typiclust(context, budget, block_size=block_size,
                              max_clusters=typiclust_max_clusters)

    def random(self, context: AcquisitionContext, budget: int) -> QueryResult:
        """Sample a uniform size-B subset; O(N) for permutation (Settles, 2009)."""
        budget = self._validate_budget(context, budget)
        generator = torch.Generator().manual_seed(int(context.seed))
        rand_selected_ids = torch.randperm(len(context.candidate_ids), generator=generator)[:budget].to(context.candidate_ids.device)
        return QueryResult(context.candidate_ids[rand_selected_ids], metadata={"seed": int(context.seed)})

    def _candidate_probabilities(self, context: AcquisitionContext) -> torch.Tensor:
        if context.probabilities is None:
            raise ValueError("this strategy requires precomputed probabilities")
        p = context.probabilities[context.rows(context.candidate_ids)].float()
        return self._stable_probabilities(p)

    @staticmethod
    def _stable_probabilities(probabilities: torch.Tensor) -> torch.Tensor:
        """Clamp a calculation copy for stable logarithms; retain source values."""
        return probabilities.clamp(1e-8, 1 - 1e-8)

    @staticmethod
    def _rank(context: AcquisitionContext, scores: torch.Tensor, budget: int, descending: bool, name: str) -> QueryResult:
        ordered_candidates = torch.argsort(scores, descending=descending, stable=True)[:budget]
        return QueryResult(context.candidate_ids[ordered_candidates], scores[ordered_candidates], {"strategy": name})

    def least_confidence(self, context: AcquisitionContext, budget: int) -> QueryResult:
        """Choose smallest max_c p(c|x), or mean_c max(p,1-p) for multilabel.

        Cost O(N*C). Uncertainty sampling baseline: Settles (2009),
        *Active Learning Literature Survey*.
        """
        budget = self._validate_budget(context, budget)
        probs = self._candidate_probabilities(context)

        if context.task == Task.multiclass:
            scores = probs.max(dim=1).values
        else:
            scores = torch.maximum(probs, 1 - probs).mean(dim=1)

        return self._rank(context, scores, budget, descending=False, name="least confidence")

    def margin(self, context: AcquisitionContext, budget: int) -> QueryResult:
        """Choose smallest p_(1)-p_(2), or mean_c |2p_c-1| for multilabel.

        Cost O(N*C). Tong and Koller (2001), *Support Vector Machine Active
        Learning with Applications to Text Classification*.
        """
        budget = self._validate_budget(context, budget)
        probs = self._candidate_probabilities(context)

        if context.task == Task.multiclass:
            top = probs.topk(2, dim=1).values
            scores = top[:, 0] - top[:, 1]
        else:
            scores = (2 * probs - 1).abs().mean(dim=1)

        return self._rank(context, scores, budget, descending=False, name="margin")

    def entropy(self, context: AcquisitionContext, budget: int) -> QueryResult:
        """Choose largest -sum_c p_c log p_c (or Bernoulli entropy sum).

        Cost O(N*C). Lewis and Gale (1994), *A Sequential Algorithm for
        Training Text Classifiers*.
        """
        budget = self._validate_budget(context, budget)
        probs = self._candidate_probabilities(context)
        if context.task == Task.multiclass:
            scores = -(probs * probs.log()).sum(dim=1)
        else:
            scores = -(probs * probs.log() + (1 - probs) * (1 - probs).log()).sum(dim=1)
        return self._rank(context, scores, budget, descending=True, name="entropy")

    def bald(self, context: AcquisitionContext, budget: int) -> QueryResult:
        """Choose largest H(mean_m p_m)-mean_m H(p_m); O(M*N*C).

        Houlsby et al. (2011), *Bayesian Active Learning for Classification
        and Preference Learning*.
        """
        budget = self._validate_budget(context, budget)
        draws = context.mc_probabilities
        if draws is None or draws.shape[0] < 2:
            raise ValueError("BALD requires at least two MC probability draws")
        draws = draws[:, context.rows(context.candidate_ids)]
        if (draws < 0).any() or (draws > 1).any():
            raise ValueError("MC probabilities must lie in [0, 1]")
        draws = self._stable_probabilities(draws)
        mean = draws.mean(dim=0)
        if context.task == Task.multiclass:
            if not torch.allclose(draws.sum(dim=2), torch.ones(draws.shape[:2]), atol=1e-3):
                raise ValueError("categorical MC probability rows must sum to one")
            predictive = -(mean * mean.log()).sum(dim=1)
            expected = -(draws * draws.log()).sum(dim=2).mean(dim=0)
        else:
            predictive = -(mean * mean.log() + (1 - mean) * (1 - mean).log()).sum(dim=1)
            expected = -(draws * draws.log() + (1 - draws) * (1 - draws).log()).sum(dim=2).mean(dim=0)
        return self._rank(context, predictive - expected, budget, descending=True, name="bald")

    def cls_al(self, context: AcquisitionContext, budget: int) -> QueryResult:
        """Choose largest max_c |p_long(c|x)-p_short(c|x)|; O(N*C).

        Geng et al. (2025), *Complementary Learning System Theory-based
        Active Learning for Audio Classification*.
        """
        budget = self._validate_budget(context, budget)
        draws = context.mc_probabilities
        if draws is None or draws.shape[0] != 2:
            raise ValueError("CLS-AL requires long- and short-term EMA probability predictions")
        rows = context.rows(context.candidate_ids)
        scores = (draws[0, rows] - draws[1, rows]).abs().amax(dim=1)
        return self._rank(context, scores, budget, descending=True, name="cls_al")

    def core_set(self, context: AcquisitionContext, budget: int,
                 block_size: int = DEFAULT_BLOCK_SIZE) -> QueryResult:
        """Farthest-first k-center (Sener & Savarese, 2018), O((N+L)D+BND).

        At each step choose argmax_x min_{z in L union S} ||x-z||^2.
        Ties follow candidate order; a cold start uses the context seed.
        The initial candidate x labeled minimum is computed in row blocks.
        """
        budget = self._validate_budget(context, budget)
        candidate_rows = context.rows(context.candidate_ids)
        labeled_rows = context.rows(context.labeled_ids)
        candidates = context.features[candidate_rows]
        if len(labeled_rows):
            labeled = context.features[labeled_rows]
            nearest = torch.cat([squared_euclidean(candidates[start:end], labeled).min(dim=1).values
                                 for start, end in _blocks(len(candidates), block_size)])
        else:
            generator = torch.Generator(device=context.candidate_ids.device)
            generator.manual_seed(int(context.seed))
            first = int(torch.randint(len(candidates), (1,), generator=generator,
                                      device=context.candidate_ids.device))
            nearest = squared_euclidean(candidates, candidates[first:first + 1]).squeeze(1)
            nearest[first] = -1
        selected, scores = [], []
        for step in range(budget):
            if not len(labeled_rows) and step == 0:
                pos = first
                score = -1.0
            else:
                pos = int(torch.argmax(nearest))
                score = float(nearest[pos])
            selected.append(int(context.candidate_ids[pos]))
            scores.append(score)
            nearest = torch.minimum(nearest, squared_euclidean(candidates, candidates[pos:pos + 1]).squeeze(1))
            nearest[pos] = -float("inf")
        return QueryResult(torch.tensor(selected, device=context.candidate_ids.device),
                           torch.tensor(scores, device=candidates.device), {"metric": "squared_euclidean"})

    def probcover(self, context: AcquisitionContext, budget: int, delta: float | None,
                  block_size: int = DEFAULT_BLOCK_SIZE, tune_delta: bool = False) -> QueryResult:
        """Choose argmax_x |{u: d(x,u)<=delta and u not covered}|.

        Yehuda et al. (2022), *Active Learning Through a Covering Lens*.
        The delta-graph is a sparse edge list built from row-blocked distances
        (as in ``deep_al/pycls/al/prob_cover.py``); greedy gains are updated
        from in-edges of newly covered points. Exact, memory O(edges + block*N),
        time O(N^2*D + edges + B*N). ``delta=None`` selects the radius from
        pool rows only (labeled plus candidates), never other feature rows.
        ``tune_delta=True`` ignores ``delta`` and uses the paper's purity
        heuristic (``purity_tuned_delta``), also on pool rows only.
        """
        budget = self._validate_budget(context, budget)
        delta_metadata = {"delta_mode": "configured"}
        candidate_rows = context.rows(context.candidate_ids)
        labeled_rows = context.rows(context.labeled_ids)
        if tune_delta:
            num_classes = context.metadata.get("num_classes")
            if not isinstance(num_classes, int) or num_classes < 2:
                raise ValueError("ProbCover tune_delta requires metadata.num_classes >= 2")
            started = time.perf_counter()
            pool_rows = context.rows(torch.cat([context.labeled_ids, context.candidate_ids]))
            delta, delta_metadata = purity_tuned_delta(context.features[pool_rows], num_classes, block_size)
            delta_metadata["delta_selection_seconds"] = time.perf_counter() - started
        elif delta is None:
            num_classes = context.metadata.get("num_classes")
            if not isinstance(num_classes, int) or num_classes < 2:
                raise ValueError("automatic ProbCover delta requires metadata.num_classes >= 2")
            from deep_al.pycls.datasets.utils.select_delta import select_delta
            started = time.perf_counter()
            pool_rows = context.rows(torch.cat([context.labeled_ids, context.candidate_ids]))
            delta = float(select_delta(context.features[pool_rows].detach().cpu().numpy(), num_classes,
                                       classifier_on_raw_images=False,
                                       prefer_cuda=context.features.device.type == "cuda"))
            delta_metadata = {"delta_mode": "automatic", "delta_heuristic": "deep_al.select_delta representation-space inflection",
                              "delta_selection_seconds": time.perf_counter() - started,
                              "delta_num_classes": num_classes,
                              "delta_selection_rows": "pool (labeled + candidates)",
                              "delta_selection_row_count": int(len(pool_rows))}
        if not math.isfinite(float(delta)) or delta <= 0:
            raise ValueError("delta must be a finite positive radius; delta=0 is not allowed as it does not allow selection to progress")
        radius = delta ** 2
        candidates = context.features[candidate_rows]
        n = len(candidates)
        device = candidates.device
        covered = torch.zeros(n, dtype=torch.bool, device=device)
        if len(labeled_rows):
            labeled = context.features[labeled_rows]
            covered = torch.cat([(squared_euclidean(candidates[start:end], labeled) <= radius).any(dim=1)
                                 for start, end in _blocks(n, block_size)])
        # Edge x -> y iff d(x, y) <= delta. nonzero() is row-major, so the
        # sources come out sorted and CSR row pointers follow from counts.
        sources, targets = [], []
        for start, end in _blocks(n, block_size):
            x, y = (squared_euclidean(candidates[start:end], candidates) <= radius).nonzero(as_tuple=True)
            sources.append(x + start)
            targets.append(y)
        sources, targets = torch.cat(sources), torch.cat(targets)
        row_ptr = torch.zeros(n + 1, dtype=torch.long, device=device)
        row_ptr[1:] = torch.cumsum(torch.bincount(sources, minlength=n), dim=0)
        by_target = torch.argsort(targets, stable=True)
        in_sources = sources[by_target]
        col_ptr = torch.zeros(n + 1, dtype=torch.long, device=device)
        col_ptr[1:] = torch.cumsum(torch.bincount(targets, minlength=n), dim=0)
        # gains[x] = number of uncovered points within delta of x.
        gains = torch.bincount(sources[~covered[targets]], minlength=n)
        del sources, by_target
        selected, scores = [], []
        chosen = torch.zeros(n, dtype=torch.bool, device=device)
        for _ in range(budget):
            masked = gains.clone()
            masked[chosen] = -1
            pos = int(torch.argmax(masked))
            selected.append(int(context.candidate_ids[pos]))
            scores.append(float(masked[pos]))
            neighbours = targets[row_ptr[pos]:row_ptr[pos + 1]]
            newly = neighbours[~covered[neighbours]]
            if len(newly):
                covered[newly] = True
                starts = col_ptr[newly]
                lengths = col_ptr[newly + 1] - starts
                offsets = torch.arange(int(lengths.sum()), device=device) - torch.repeat_interleave(
                    torch.cumsum(lengths, dim=0) - lengths, lengths)
                losers = in_sources[torch.repeat_interleave(starts, lengths) + offsets]
                gains -= torch.bincount(losers, minlength=n)
            chosen[pos] = True
        return QueryResult(torch.tensor(selected, device=context.candidate_ids.device),
                           torch.tensor(scores, device=device),
                           {"delta": delta, "metric": "euclidean", "graph_edges": int(len(targets)),
                            **delta_metadata})

    def max_herding(self, context: AcquisitionContext, budget: int, sigma: float = 1.0,
                    block_size: int = DEFAULT_BLOCK_SIZE,
                    kernel_memory_gb: float = DEFAULT_KERNEL_MEMORY_GB) -> QueryResult:
        """Choose argmax_x mean_u max(0,K(x,u)-covered(u)); O(N^2*D+B*N^2).

        Sutherland, Noh, and Bae (2024), *Generalized Coverage for More
        Robust Low-Budget Active Learning*.
        The float32 N x N kernel is kept when it fits in ``kernel_memory_gb``;
        otherwise kernel rows are recomputed in blocks at every greedy step
        (exact, O(B*N^2*D) time, O(block*N) memory). Gains are always
        reduced in row blocks so no second N x N temporary is created.
        """
        budget = self._validate_budget(context, budget)
        if not math.isfinite(sigma) or sigma <= 0:
            raise ValueError("max_herding requires finite positive sigma")
        candidate_rows = context.rows(context.candidate_ids)
        labeled_rows = context.rows(context.labeled_ids)
        candidates = context.features[candidate_rows]
        n = len(candidates)
        dense = n * n * 4 <= float(kernel_memory_gb) * 1024 ** 3
        kernel = rbf_kernel(candidates, candidates, sigma) if dense else None

        def kernel_rows(start: int, end: int) -> torch.Tensor:
            return kernel[start:end] if dense else rbf_kernel(candidates[start:end], candidates, sigma)

        if len(labeled_rows):
            labeled = context.features[labeled_rows]
            covered = torch.stack([rbf_kernel(labeled[start:end], candidates, sigma).max(dim=0).values
                                   for start, end in _blocks(len(labeled), block_size)]).max(dim=0).values
        else:
            covered = torch.zeros(n, device=candidates.device)
        chosen = torch.zeros(n, dtype=torch.bool, device=candidates.device)
        selected, scores = [], []
        for _ in range(budget):
            gains = torch.cat([(kernel_rows(start, end) - covered.unsqueeze(0)).clamp_min(0).mean(dim=1)
                               for start, end in _blocks(n, block_size)])
            gains[chosen] = -1
            pos = int(torch.argmax(gains))
            selected.append(int(context.candidate_ids[pos]))
            scores.append(float(gains[pos]))
            block_start, block_end = _block_containing(pos, n, block_size)
            row = kernel_rows(block_start, block_end)[pos - block_start]
            covered = torch.maximum(covered, row)
            chosen[pos] = True
        return QueryResult(torch.tensor(selected, device=context.candidate_ids.device),
                           torch.tensor(scores, device=candidates.device),
                           {"sigma": sigma, "kernel": "rbf", "dense_kernel": dense})

    def typiclust(self, context: AcquisitionContext, budget: int,
                  block_size: int = DEFAULT_BLOCK_SIZE,
                  max_clusters: int = TYPICLUST_MAX_CLUSTERS) -> QueryResult:
        """TypiClust (Hacohen, Dekel & Weinshall, ICML 2022), as in the official code.

        Follows ``deep-al/pycls/al/typiclust.py`` of github.com/avihu111/TypiClust:

        1. k-means over the labeled + unlabeled pool into
           ``K = min(|L| + B, max_clusters)`` clusters (``KMeans`` for K <= 50,
           otherwise ``MiniBatchKMeans(batch_size=5000)``).
        2. Drop clusters of size <= ``MIN_CLUSTER_SIZE`` (5); sort the rest by
           fewest labeled members, then largest size. The order is fixed for the
           round.
        3. For pick i, take cluster ``i mod #clusters`` and add its most typical
           unlabeled member. Typicality is 1 / (mean squared L2 distance to
           ``min(20, m // 2)`` nearest unlabeled members + 1e-5), with m the
           unlabeled members left in the cluster. The official code computes it
           with faiss ``IndexFlatL2``, which returns squared distances. Paper
           Eq. 4 says plain Euclidean distance; the code is followed here.

        Differences from the official code, none of which change a normal round:
        k-means is seeded from the context seed (the official calls are unseeded)
        with the 2022 scikit-learn ``n_init`` defaults (10 and 3) given
        explicitly. Clustering uses pool rows only: the official code clusters
        every training feature, validation split included, and then selects from
        labeled + unlabeled. A cluster with no unlabeled member left is passed
        over, where the official code would fail. Distances are exact, in row
        blocks, not faiss. The labeled points in this module's pool replace the
        official ``lSet``.
        """
        budget = self._validate_budget(context, budget)
        if isinstance(max_clusters, bool) or int(max_clusters) < 1:
            raise ValueError("typiclust max_clusters must be a positive integer")
        import numpy as np
        from sklearn.cluster import KMeans, MiniBatchKMeans

        labeled_rows = context.rows(context.labeled_ids)
        candidate_rows = context.rows(context.candidate_ids)
        n_labeled = len(labeled_rows)
        features = context.features[torch.cat([labeled_rows, candidate_rows])].float()
        seed = int(context.seed)
        num_clusters = min(n_labeled + budget, int(max_clusters), len(features))
        array = features.detach().cpu().numpy().astype(np.float32)
        if num_clusters <= 50:
            clusterer = KMeans(n_clusters=num_clusters, n_init=10, random_state=seed)
            algorithm = "KMeans(n_init=10)"
        else:
            clusterer = MiniBatchKMeans(n_clusters=num_clusters, batch_size=5000, n_init=3, random_state=seed)
            algorithm = "MiniBatchKMeans(batch_size=5000, n_init=3)"
        clusters = clusterer.fit_predict(array).astype(np.int64)

        cluster_ids, sizes = np.unique(clusters, return_counts=True)
        labeled_counts = np.array([int((clusters[:n_labeled] == cid).sum()) for cid in cluster_ids], dtype=np.int64)
        keep = sizes > TYPICLUST_MIN_CLUSTER_SIZE
        if not keep.any():
            raise ValueError(f"TypiClust: all {len(cluster_ids)} clusters have <= {TYPICLUST_MIN_CLUSTER_SIZE} "
                             f"points; lower acquisition.typiclust_max_clusters")
        # Ascending labeled count, then descending size; ties keep cluster-id order
        # (pandas sort_values on two columns is a stable lexsort).
        kept_ids, kept_sizes, kept_counts = cluster_ids[keep], sizes[keep], labeled_counts[keep]
        order = kept_ids[np.lexsort((kept_ids, -kept_sizes, kept_counts))]

        available = np.ones(len(features), dtype=bool)
        available[:n_labeled] = False
        selected, typicalities = [], []
        for i in range(budget):
            members = None
            for offset in range(len(order)):
                cid = order[(i + offset) % len(order)]
                positions = np.flatnonzero((clusters == cid) & available)
                if len(positions):
                    members = positions
                    break
            if members is None:
                raise ValueError("TypiClust: every kept cluster is exhausted; budget exceeds their unlabeled members")
            k = min(TYPICLUST_K_NN, len(members) // 2)
            if k == 0:
                # Official: a 0-neighbour search gives NaN typicality; argmax returns the first member.
                local, typicality = 0, float("nan")
            else:
                member_features = features[torch.as_tensor(members)]
                parts = []
                for start, end in _blocks(len(members), block_size):
                    distances = squared_euclidean(member_features[start:end], member_features)
                    own = torch.arange(end - start)
                    distances[own, own + start] = float("inf")
                    parts.append(distances.topk(k, largest=False).values.mean(dim=1))
                scores = 1.0 / (torch.cat(parts) + 1e-5)
                local = int(torch.argmax(scores))
                typicality = float(scores[local])
            position = int(members[local])
            selected.append(int(context.candidate_ids[position - n_labeled]))
            typicalities.append(typicality)
            available[position] = False
        return QueryResult(torch.tensor(selected), torch.tensor(typicalities),
                           {"implementation": "official (avihu111/TypiClust)", "num_clusters": int(num_clusters),
                            "max_clusters": int(max_clusters), "clusters_kept": int(len(order)),
                            "min_cluster_size": TYPICLUST_MIN_CLUSTER_SIZE, "k_nn": TYPICLUST_K_NN,
                            "kmeans": algorithm, "typicality_distance": "squared_euclidean"})

    def typiclust_old(self, context: AcquisitionContext, budget: int,
                      block_size: int = DEFAULT_BLOCK_SIZE) -> QueryResult:
        """DEPRECATED pre-2026-12-23 TypiClust variant; use ``typiclust``.

        Kept so earlier runs can be reproduced. It deviates from the paper:
        it clusters only the unlabeled candidates into B clusters (ignores the
        labeled set), keeps clusters of any size and takes one pick per cluster.
        Local density is the mean Euclidean distance to up to 20 nearest cluster
        neighbors, found with a row-blocked top-k.
        """
        budget = self._validate_budget(context, budget)
        from sklearn.cluster import KMeans

        candidate_rows = context.rows(context.candidate_ids)
        candidates = context.features[candidate_rows]
        candidates_array = candidates.detach().cpu().numpy()
        clusters = KMeans(n_clusters=budget, random_state=int(context.seed), n_init=10).fit_predict(candidates_array)
        selected, densities = [], []
        observed = sorted(set(int(v) for v in clusters))
        for cluster_id in observed:
            positions = torch.where(torch.as_tensor(clusters) == cluster_id)[0]
            members = candidates[positions]
            if len(positions) == 1:
                local, density = 0, float("inf")
            else:
                k = min(20, len(members) - 1)
                parts = []
                for start, end in _blocks(len(members), block_size):
                    distances = squared_euclidean(members[start:end], members).sqrt()
                    own = torch.arange(end - start, device=distances.device)
                    distances[own, own + start] = float("inf")
                    parts.append(distances.topk(k, largest=False).values.mean(dim=1))
                mean_distance = torch.cat(parts)
                local = int(torch.argmin(mean_distance))
                density = float(-mean_distance[local])
            selected.append(int(context.candidate_ids[positions[local]]))
            densities.append(density)
        selected_set = set(selected)
        for sample_id in context.candidate_ids.tolist():
            if len(selected) == budget:
                break
            if int(sample_id) not in selected_set:
                selected.append(int(sample_id))
                densities.append(float("nan"))
                selected_set.add(int(sample_id))
        return QueryResult(torch.tensor(selected), torch.tensor(densities),
                           {"clusters_requested": budget, "clusters_observed": len(observed),
                            "density_neighbors": 20, "empty_cluster_policy": "fill with lowest global candidate IDs"})
