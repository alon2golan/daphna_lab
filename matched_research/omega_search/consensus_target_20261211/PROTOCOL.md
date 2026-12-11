# Consensus targets for MaxHerding

Only target embeddings inside the acquisition kernel change. For each eligible unit embedding $z_j$, take its 13 nearest other eligible images under the archived raw Gaussian (ties use local training-row order). Form $m_j$ as their mean and $t_j=(z_j+m_j)/\|z_j+m_j\|$. This minimizes $\|t-z_j\|^2+\|t-m_j\|^2$ over unit vectors.

A candidate image $i$ represents every target $j$ with similarity $K_{ij}=\exp(-\|z_i-t_j\|^2)$, using the exponent in the archived $h=1$ MaxHerding kernel. Start with $C_j=0$; repeatedly select the candidate with the largest $\sum_j\max(0,K_{ij}-C_j)$, then update $C_j=\max(C_j,K_{ij})$. All weights are one. Candidate images, MLP training features and 1NN evaluation features remain the raw bank. Only eligible training embeddings enter the selector.

For unit embeddings let $\mu_j=(z_j+m_j)/2$ and $\rho_j=\|\mu_j\|$. Giving the target half the mass and its neighbors the other half, the weighted geometric mean of their original affinities to candidate $i$ equals $\exp[-2(1-\rho_j)] K_{ij}^{\rho_j}$. The pilot uses only the consensus direction; the concentration $\rho_j$ is a possible future ablation.

The archived neighbor-V-optimal trial averaged local features to estimate target weights; it retained raw-to-raw similarities. The metric-neighbor trial tested a geometry for neighborhood construction. Neither archived protocol used this directed raw-candidate-to-smoothed-target kernel. Related prior work uses direct and two-hop graph relationships for class-balanced selection. [Rustamov et al., MICCAI 2026](https://arxiv.org/abs/2606.22002)

The staged grid uses SimCLR CIFAR-100 and BYOL ImageNet50, budgets 100, 400, 800 and 1,400, seed 0, clean labels and symmetric 20/30/40/50% noise. CIFAR-100N uses the aligned fixed human vector. Both readouts are paired with ordinary MaxHerding, full-pool classifier-margin U-Herding, fixed 0.65 ProbCover and calibrated ProbCover on the same evaluation rows and annotation vectors. A small asymmetric oracle test checks greedy orientation, ties, and self-exclusion. Each bank must also reproduce the archived raw-kernel first 100 selections before fitting. No smoothed-both-ends result is available in this pilot.


**Promotion gate fixed before classifier outcomes.** At each budget, subtract the highest MLP accuracy of the four references from candidate MLP accuracy. A condition passes with at least three strict wins at the four budgets and a mean of those four gains of at least +0.50 percentage points. A bank advances if clean passes or if at least three of the four symmetric noise rates pass. Report CIFAR-100N and 1NN separately. The export includes each reference comparison, each budget’s strongest reference and gain, and condition-level and bank-level decisions. One seed makes this a screening decision.

**Phoenix submission.** SimCLR selector, fit and export are 32909485, 32909486 and 32909487. ImageNet50 jobs are 32909488, 32909489 and 32909490, respectively. Each bank keeps its scheduler IDs in `{select,fit,export}.id` under `/cs/labs/daphna/tomn/projects/covherding_consensus_target_20261211`.
