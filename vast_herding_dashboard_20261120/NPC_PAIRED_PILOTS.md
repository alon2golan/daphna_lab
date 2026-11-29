### Development results

**Full initial grid.** At five budgets and seven noise settings on seeds 71–73, rival-margin recentering averaged 45.05%, plain recentering 44.88%, cosine 1NN 46.40% and released NPC 44.14%. The rival margin added 0.17 pp. Moving the centers cost accuracy against 1NN. Raw graph votes averaged 47.20%, centered angular class prototypes 49.48%, global-metric prototypes 49.66% and local-metric prototypes 50.11%.

**Smaller exploratory screens.** Most covered nine cells on seed 71 (clean, symmetric 50%, asymmetric 40%, at 400, 1,200 and 2,000 labels). The same test images were reused while developing the methods. Scores in this table are descriptive. Selected methods have a separate fresh-seed grid under **Accuracy vs. reference**.

| Idea tested | What the pilot showed |
|---|---|
| Class means versus individual examples | A centered angular prototype was a stronger control than raw graph voting. Global/local covariance and the Hellinger map went forward. |
| Prototype refinement using unlabeled examples | Plain, soft and rival-weighted updates failed to beat the starting prototype consistently. Requiring independent agreement usually hurt. |
| Neighbor-correlation spectral metrics | Positive eigenspaces, a Gaussian distance metric and whitening were compared. Partial local residual whitening had the best unit-prototype mean in this screen. |
| AUM weighting and restoring rejected labels | Downweighting within a retained class helped little. Giving all rejected observations half weight recovered about half a point on the partial grid. |
| Kernel prototypes and adjustment for self-similarity | Increasing the angular kernel power and estimating the diagonal from neighbors failed to improve the linear prototype. |
| Shrunk Fisher metrics and class subspaces | Between-class decorrelation, within-class covariance, collaborative reconstruction and subspace corrections produced small or negative changes. |
| Unlabeled landmarks | Random and spherical k-means landmarks trailed the angular readout. |
| Class-prior calibration | Fitting balanced probabilities helped some centered prototypes. The gain was smaller with the local metric. |
| Estimated label-confusion matrix | Separating the AUM-kept and rejected transitions worsened asymmetric 50% on the pilot seed. |
| Class-specific variances | Gaussian likelihoods with class-specific variances performed poorly. The best diagonal cosine correction added less than 0.2 pp on the small local-metric screen. |
| Feature activation powers | Square-root and 0.75 powers helped when followed by whitening. Aggressive powers and sparse top-channel maps hurt. |
| Graph residuals | A fixed graph/prototype blend helped slightly. Correcting leave-one-out residuals gave smaller gains. |
| Variance stabilization and activation presence | Feature-wise adaptive powers, activation-presence likelihoods, radial weights and debiased centroid norms did not yield a clear gain over simple alternatives. |

Earlier, separate studies included runner-up capping, square-root path counts, AUM ranking, protected VAST and backup coverage. The main dashboard's **Graph votes** page keeps its existing scope. The new paired studies use zero clean rechecks.

**Acquisition screens.** On a seed-71 clean fixed-radius greedy screen without AUM, inverse-degree coverage reduced 1NN accuracy; positive-degree weighting gave small late-budget gains and hurt early. Replacing target balls with fixed-size neighbor lists, reopening covered targets, weighting pseudo-class counts, and leverage-weighting uncovered targets gave mixed results. These screens use clean acquisitions and different downstream controls. The full native release comparison is under **Inverse-degree acquisition** and **Degree-weighted acquisition**. A leave-one-out class-mean margin improved retained-label purity on several noisy draws but often reduced class-prototype accuracy. On nine development cells, reversing the direction of the last three graph steps and normalizing class vote vectors gained 1.32 pp over the raw graph. It still trailed the class prototypes. Rebuilding the graph in Hellinger coordinates improved both graph controls; the local-versus-global covariance difference in the revised graph was 0.07 pp.

**Native acquisition follow-up.** Positive-degree weighting gained 0.14 pp on seed 71 across 15 cells. It lost all five clean cells and won seven of the eight later-budget cells under symmetric 50% or asymmetric 40%. On the three fresh seeds it lost 0.90 pp across the predeclared 24 noisy settings, winning 3/24 against released NPC. Across the full 35 settings, it lost 0.79 pp.
