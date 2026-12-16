# Can the local covariance idea improve which images we label?

[Moving the average](VIEW_AVERAGE.md) hurt both CIFAR-100 banks. Keep the fixed overlap r = (a² + b²)/2. Retain exactly the graph cosine a and change only the second cosine b, used inside the acquisition weight. These are the previously studied local and global representations, applied only to redundancy between a selected image and a target. The full kernel, balls, graph construction, evaluation features and 1NN prediction remain unchanged.

Let x_i be the original unit feature. For Local use d_i = x_i − mean of the 13 original neighbors. For Global use d_i = x_i. Form D = (1/N) sum_i (d_i−mean d)(d_i−mean d)^T over training pool images only. Take f_i = unit(D^(−1/4)(x_i−mean x)), with eigenvalues floored at 10^−6 of their mean. Use b_sj = f_s^T f_j. The control uses D=I. The hope is to reduce redundancy caused by directions with high within-neighborhood variability. Reuse the same three-bank validation rule and all five banks, budgets and clean, human and synthetic conditions in VIEW_AVERAGE.md. Advance to MLP by the same criterion. Reuse the verified baseline from that screen and record the selected membership changes against it.

## Result

The local selector ranked better than global by worst-bank validation gain, but both reduced validation scores in every primary bank. Neither qualified for MLP. The manifest hash is f668e557cac6dd69e9b6946392666a2a3c46aba795b82b2e6d62764aca03581f. At 1,400 the two selectors differed from the fixed mix by 40 and 48 images on BYOL, 72 and 88 on SimCLR, and 59 and 71 on ImageNet50.

| 1NN, 100–1,400 | Local vs strongest family | Global vs strongest family |
|---|---:|---:|
| Clean CIFAR-100 BYOL | 8/14 +0.352 | 11/14 +0.543 |
| Clean CIFAR-100 SimCLR | 14/14 +0.716 | 14/14 +0.669 |
| Clean ImageNet50 BYOL | 13/14 +0.769 | 12/14 +0.709 |
| Symmetric 20–50% | 66/168 −0.241 | 70/168 −0.335 |
| Asymmetric 20–50% | 82/168 −0.037 | 88/168 −0.060 |
| Human CIFAR-100N | 14/28 +0.074 | 14/28 +0.152 |

On clean data the extra local transform wins only 7/42 vs the otherwise identical fixed mix (−0.115 points). Global wins 12/42 (−0.088). There is no evidence here that the prior classifier gains carry over to acquisition. [Reproduction and dashboard](VIEW_AVERAGE.md).
