# Local signal as a MaxHerding target weight

A classifier gain on the same labeled images cannot establish better selection. This follow-up changes only the target weights of the raw full-pool Gaussian MaxHerding objective. The test-set radius study does not enter this method. The classifier ablation suggested using inverse local covariance as a metric. Keep the label budget, seed, batch size 100, h = 1 and original downstream classifiers fixed.

For each normalized training feature zⱼ, average its 13 closest other eligible training features to get mⱼ. Let μ be the pool mean and C the centered covariance of zⱼ−mⱼ. Floor eigenvalues at one millionth of their mean. Define

    signal_j = (m_j − μ)ᵀ C⁻¹ (m_j − μ)
    ω_j = signal_j / mean(signal)
    gain(i) = sum_j ω_j max(0, exp(−‖z_i − z_j‖²) − coverage_j).

Start empty and select the highest gain, updating coverage after every pick. The constant rescaling leaves the objective ranking unchanged. The raw Gaussian kernel never changes. The hypothesis is that neighborhoods visibly different from the background in directions with low local variance carry stronger class evidence. Under a working Gaussian model with covariance C, signal/2 is exactly the KL divergence between two distributions with means mⱼ and μ. The covariance is a proxy for nuisance variation. There is no guarantee it equals within-class scatter.

The controls use (1) the ordinary unit weight, (2) global covariance of z instead of local C, or (3) zⱼ in place of mⱼ with the same local C. The estimators use the eligible training pool only. The input normalization and graph are verified against the original local classifier archive. No class prototype, human label or test image enters selection.

Use clean and symmetric/asymmetric 20/30/40/50 on CIFAR-100 BYOL/SimCLR and ImageNet50 BYOL, plus official fixed CIFAR-100N separately after full alignment validation. Score original cosine 1NN every 100 up to 1,400. Evaluate the primary weight by native MLP at 100,400,800,1400 with the same selected set. Keep unit MaxHerding, classifier U-Herding, both historical and calibrated ProbCover in the main comparison. Check all published controls separately. For promotion, require three strict wins and +0.50 pp average against the pointwise best of four on clean or at three rates in a noise family. Advance with both control weights, including paired CIFAR-100N. One bank or one classifier by itself cannot support the project goal.
