# Predict class membership while accounting for uncertainty in the class center

Frozen before fitting the first candidate. This is a classifier experiment on exactly the same MaxHerding examples and ordinary observed labels. Its nearest-class-mean reference treats a class defined by one image and one defined by 15 consistent images as equally certain directions. The only changed component is the class score. The original centered, normalized, local-covariance image transform and all acquisitions are fixed. Also repeat on the matched global transform without choosing between them from the test results.

For each observed class $c$, count its labeled images $n_c$ and sum their unit feature vectors $R_c$. Estimate the common signal from the mean dot product of two distinct images with the same observed class. It can be computed without forming pairs:

$$r=\frac{\sum_c (\|R_c\|^2-\sum_{i:y_i=c}\|v_i\|^2)}{\sum_c n_c(n_c-1)}.$$

If there are no pairs or $r\le 0$, use the original cosine score. Otherwise constrain $r$ below one by machine precision and put $\lambda=(1-r)/r$. Only labels already acquired enter this estimate. Correlated or mislabeled examples can bias it.

Use the spherical Gaussian working model $\mu_c\sim N(0,rI/d)$ and $v_i\mid\mu_c\sim N(\mu_c,(1-r)I/d)$. Given the labels, the posterior mean of the class center is $m_c=R_c/(n_c+\lambda)$. The predictive covariance for the next image is $(1-r)b_c I/d$ with $b_c=1+1/(n_c+\lambda)$. For a test feature $v$, choose the observed class minimizing

$$\frac{\|v-m_c\|^2}{(1-r)b_c}+\log b_c.$$

These are the Gaussian log likelihood terms divided by a common positive factor. The class prior is uniform over observed classes. Accounting for uncertainty changes both distance scale and volume. Ordinary cosine uses $v^\top R_c/\|R_c\|$. Compare unnormalized Euclidean class means, the same shrunken mean with $b_c=1$, and a geometric median for each class as controls. A constant class size makes the final volume and scale common across classes.

Score the reconstructed 45k CIFAR-100 SimCLR bank first, on clean, symmetric and asymmetric 20/30/40/50% and official CIFAR-100N. Check the complete CIFAR human and clean vectors before subsetting. Verify unchanged cosine predictions or accuracies and exact labeled membership at every budget. Report all 14 budgets and compare at the four available native checkpoints to the strongest original MLPs, diffusion, same-label classifier controls and both ordinary prototype geometries. Advance to the original CIFAR and ImageNet50 banks if the primary local rule achieves at least three strict wins and +0.50 pp against the strongest expanded and ordinary prototype controls on clean, or separately at three of four rates in one synthetic family. Assess the Gaussian score against its simpler shrunken-mean control too. This is a test of an empirical-Bayes score in this active-learning setting. Gaussian likelihood classifiers and prototype estimation for noisy few-shot learning have prior work. [Bateni et al., CVPR 2020](https://www.cs.ubc.ca/~lsigal/Publications/cvpr2020bateni.pdf) · [Liang et al., CVPR 2022](https://openaccess.thecvf.com/content/CVPR2022/html/Liang_Few-Shot_Learning_With_Noisy_Labels_CVPR_2022_paper.html).
