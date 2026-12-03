# Predictive variance as the target weight

Use the native Gaussian MaxHerding selector, clean test labels, training split and all-label evaluators throughout. At each new batch, describe an eligible target j by a vector h_j. In the first arm it is the unit BYOL feature. In the second it is the arithmetic mean of the 13 nearest **other** unit features in the eligible pool (stable row-index ties). Keep the mean's length. The native graph also uses 13 neighbors. This averaging changes the weights only; the Gaussian coverage kernel still uses the original features.

Let A = I + Σ_{i purchased} h_i h_iᵀ and M = Σ_{pool j} h_j h_jᵀ/N. A unit prior precision and unit observation noise specify a working ridge model, without fitting hyperparameters on test scores. Its mean predictive parameter variance is tr(M A⁻¹). A single new observation at j changes A to A + h_j h_jᵀ. Subtracting the two traces with the Sherman–Morrison identity gives the exact target weight

    omega_j = h_jᵀ A⁻¹ M A⁻¹ h_j / (1 + h_jᵀ A⁻¹ h_j).

The score is large if learning along direction h_j would reduce uncertainty at many other pool images. The neighborhood-averaged arm asks whether shared local directions are more valuable than each individual feature. Predictions and test accuracy still use the original MLP and cosine 1NN. The formula is exact for the working linear model; it serves as a coverage priority for nonlinear classification. Each arm reuses one label-independent purchase history across the ten annotation conditions, with the exact uniform first 100 and a dense replay check for the first changed batch.

Integrated predictive variance and transductive experimental design predate this study. The proposed experiment uses the single-point utility as a frozen *target* weight inside batch MaxHerding. [Yu, Bi and Tresp, ICML 2006](https://www.dbs.ifi.lmu.de/~tresp/papers/icml2006_actv.pdf). [Ash et al., NeurIPS 2021](https://proceedings.neurips.cc/paper_files/paper/2021/file/4afe044911ed2c247005912512ace23b-Paper.pdf)
