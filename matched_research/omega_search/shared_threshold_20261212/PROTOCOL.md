# Shared coverage thresholds in MaxHerding

Fixed before computing these orders. The opportunity-count weight in [ProbCover](../shared_replacements_20261212/PROTOCOL.md) passed the clean SimCLR screen. The earlier count-only Gaussian weight missed (+0.04 pp on the re-extracted SimCLR screen). That count gives a tiny improvement and a large one equal credit. The next experiment keeps MaxHerding's original full pool, kernel, batch size, ordered ties, evaluator and labels, changing only its target weight.

For current coverage $C_j=\max_{l\in L} K_{lj}$, a center $i$ can newly cover target $j$ at exactly the thresholds in $(C_j,K_{ij}]$. Its ordinary gain $G_{ij}=[K_{ij}-C_j]_+$ is the length of that interval. Sample uniformly from all the available (center, threshold) pairs for target $j$, and pick one of its 13 closest other eligible images $t$ uniformly. What is the probability the SAME center also newly covers $t$ at the SAME threshold?

$$
\omega_j = \frac{\sum_{t\in N_{13}(j)}\sum_i[\min(K_{ij},K_{it})-\max(C_j,C_t)]_+}
{13\sum_i [K_{ij}-C_j]_+}.
$$

An empty interval has length zero. If a target has no remaining gains, it contributes zero. Revert to unit weight if the entire vector is zero. Example with one useful center and a single neighbor, intervals (.4,.8] and (.6,.9] give .2/.4 = .5. The count-only control returns 1. For a binary radius graph every nonempty interval is (0,1], so the formula reduces exactly to the shared ProbCover rule. Both formulas lie in [0,1] before the all-zero fallback. This construction uses a directional overlap of interval lengths. The symmetric weighted Jaccard similarity instead divides an overlap by a union.

Start both arms from the same 100 native MaxHerding images. Every 100 labels, freeze the weights, select 100 greedily with the ordinary score $\sum_j \omega_j G_{ij}$, updating coverage after each choice. Use the same clean and noisy labels as the references, without any relabeling. Replay all 1,400 unit-weight choices. Compare with the count-only ablation that replaces interval lengths by nonempty indicators for each target and counts centers improving both. No test results affect orders.

Clean data is primary. For the native 300-epoch MLP screen use 100/400/800/1,400 and raw cosine 1NN every 100 through 1,400. Use CIFAR-100 BYOL, CIFAR-100 SimCLR and ImageNet50 BYOL. Include symmetric and asymmetric 20/30/40/50% and separately the official fixed CIFAR-100N vector, verified against all 50,000 clean training labels before indexing. Evaluate on original clean test labels. Match controls by bank, annotation hash, seed and budget. Advance to all 14 MLP budgets for 3/4 strict wins and at least +0.50 pp mean over the pointwise strongest of MaxHerding, classifier U-Herding and ProbCover in clean or at three noise rates in one family. Require a positive average over count-only for attributing a gain to the threshold. Compare with the full eight-method panel where available. This is an exploratory variant following the binary screen on the same benchmark.

[Generalized coverage](https://www.ecva.net/papers/eccv_2024/papers_ECCV/html/11051_ECCV_2024_paper.php) · [ProbCover](https://arxiv.org/abs/2205.11320) · [Consistent sampling and weighted overlap](https://www.microsoft.com/en-us/research/publication/consistent-weighted-sampling/)
