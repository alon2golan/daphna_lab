# A prototype supported by other images of the same class

Freeze before scoring. Leave every label, MaxHerding choice and evaluation image fixed. Start from our local-covariance nearest-class-mean classifier. Its existing unit feature for image \(i\) is \(v_i\). The reference direction for observed class \(c\) is the normalized sum \(m_c=\sum_{i:y_i=c}v_i\). Change only the vector used for this class.

1. From **all eligible training features**, compute their mean \(\bar v\), centered vectors \(x_i=v_i-\bar v\) and population covariance \(C=N^{-1}\sum_jx_jx_j^\top\). Test images never enter these quantities.
2. With the \(n_c\) labeled examples of this observed class, let \(r_c=\sum x_i\). Add one correction to the old vector:

\[
a_c=\sum_{i:y_i=c}x_i[x_i^\top(r_c-x_i)]-(n_c-1)C r_c,\qquad
p_c=\operatorname{unit}(m_c+a_c).
\]

The first term counts alignment with the *other* images called \(c\). The second subtracts the alignment expected from the entire training population. Each singleton gets exactly its original vote. Predict the observed class with largest \(v_{\rm test}^\top p_c\). Use the preexisting original sum as fallback for a zero corrected sum.

3. The correction equals \(\sum_{i\ne k}(x_i x_i^\top-C)x_k\). For iid draws from one observed class with mean \(\mu_c\) and raw second moment \(M_c\), its expectation is \(n_c(n_c-1)(M_c-C)\mu_c\). For a balanced population, independent symmetric wrong-class noise gives observed-class moments \(\lambda\mu_c\) and \(\lambda M_c+(1-\lambda)C\), since the centered pool mean is zero. Thus the expected extra direction shrinks by \(\lambda^2\), with \(\lambda=1-\eta C_{\rm classes}/(C_{\rm classes}-1)\). This is a fixed-distribution population statement. Active samples, class imbalance, finite noise draws and the normalization of each class direction can change the outcome.
4. Compare the original mean, the same correction before background subtraction, and genuine Liang et al. similarity-weighted prototypes. For the latter give each support a softmax weight from its average cosine to its other observed classmates at the paper's \(T=0.2\). Evaluate it with the same cosine head and separately with squared-Euclidean nearest prototype. Also compare with the best native acquisition and classifier controls, including original NPC, global and local prototypes, registered graph diffusion and Correct & Smooth wherever available. Evaluate a matched global covariance geometry separately.

Contrastive PCA subtracts a background covariance. Liang et al. already weight class support by within-class similarity. The proposed difference is the distinct-pair estimate of above-background support added to the base class vector. [Contrastive PCA](https://www.nature.com/articles/s41467-018-04608-8) · [Liang et al., CVPR 2022, §4.2](https://openaccess.thecvf.com/content/CVPR2022/html/Liang_Few-Shot_Learning_With_Noisy_Labels_CVPR_2022_paper.html).

5. Primary screen at 100, 400, 800 and 1,400 labels, using fresh CIFAR-100 SimCLR and two distinct STL-10 SimCLR annotation draws locally. Obtain original CIFAR BYOL/SimCLR and ImageNet50 BYOL scores when accessible. Include clean, symmetric 20–50%, all available asymmetric 20–50% and aligned fixed CIFAR-100N separately on CIFAR. Require ≥3/4 strict wins and ≥+0.50 pp versus the strongest **complete** comparison at clean or at three of four symmetric rates. Require positive mean vs both background ablation and published Liang in each passing setting and reproduce the same primary local head. A passed screen warrants all 14 budgets and independent annotation draws. Stock classifier gains and acquisition changes will be reported separately.
