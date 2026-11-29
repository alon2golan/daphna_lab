# Gaussian boundary margin for 1NN confidence

Use the archived MaxHerding acquisitions on the 45,000-image BYOL pool. At each of 400, 800, 1200, 1600 and 2000 labels, predict all 10,000 original clean test labels by cosine 1NN. The prediction is the stored observed annotation of the closest acquired point, under clean, symmetric/asymmetric 20/30/50% or original human CIFAR-100N observations. The predictions, classifier and acquired rows are identical across scores.

For a test point x and acquired anchor a_r of distance d_r, rank anchors nearest first (a_1 supplies the predicted class). Let b_r be the exact probability of the nearest backup having rank r, conditional on excluding a_1 in bootstrap sampling (as in the bootstrap experiment). Replace each disagreement vote with the same vote times a geometric discount

    sigma = d_1 / sqrt(embedding_dimension)
    h_r = 2 Phi(−(d_r²−d_1²) / (2 sigma ||a_r−a_1||))
    u = sum_{r≥2} b_r 1[label_r ≠ label_1] h_r.

An isotropic, mean-zero Gaussian perturbation has RMS length d_1 with this scale. Projecting the perturbation on the link between a_1 and a_r gives exactly h_r/2 as the probability that a_r becomes closer than a_1. The weighted sum is an uncertainty score for the current 1NN prediction. It estimates the chance of disagreement with this randomly chosen backup, not the event that any backup wins. Fix the discount and its scale throughout. Tied or zero-distance degenerate boundaries use zero when the two anchors cannot exchange strict order.

Direct comparator is exact backup bootstrap without the discount. Include the unmodified 1NN accuracy without rejection, ordinary 10-NN label confidence and the released default Google Trust Score on each cell that supports it. Outcomes are 1NN error AUROC and 1NN accuracy among the 90% or 80% most trusted test examples. Average uniformly over ties at rejection cutoffs. Report clean, symmetric, asymmetric, and fixed human as separate domains; use identical valid cells when assessing the release. This is a confidence-ranking study. It buys no labels.

Predeclared gate: replicate on two fresh pool/annotation draws only if the same metric in a prespecified domain beats both bootstrap and released Trust on their common cells by >0.01 AUROC or >1 percentage point selective accuracy. Report the full screen regardless. [Released Trust Score and KNN confidence](https://github.com/google/TrustScore)
