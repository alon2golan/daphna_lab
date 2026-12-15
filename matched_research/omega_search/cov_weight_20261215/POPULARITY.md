# Does weighting a target by its usefulness to neighbors help?

Vote sharing favors sparsely connected images because a vote is divided among fewer recipients. CIFAR BYOL sometimes loses accuracy as more labels are added. Change only the target weight. Give every eligible training image one vote and let it choose one nearby image uniformly to stand for it. The expected number of votes received by j is omega_j. It sums to the pool size. Compare two ways to choose a neighbor, either in its original ProbCover ball (primary) or its list of 13 nearest neighbors plus itself (control). Use the same weight throughout. No labels, validation images or test data enter the weight.

Test independently with tuned plain ProbCover and the shared vote score from zero, and with full-pool bandwidth-one MaxHerding after its original first 100 labels. Verify all uniform controls. Use the same 20 budgets and all conditions including the aligned human vector. Primary outcome against the three original references on clean cosine 1NN, 100 through 1,400. A candidate should win at least 12 times and gain 0.5 pp or more on all three starting banks. Keep other encoders in reserve. Results are exploratory.

## Outcome

Neither weighting generalizes. On the clean three-bank comparison against the best of the three main references, ball votes on plain ProbCover average −0.26, −0.11 and −0.86 pp on CIFAR BYOL, SimCLR and ImageNet50 respectively. On MaxHerding the corresponding deficits are −5.64, −1.19 and −0.34. Weighted shared votes improve over the references on SimCLR and ImageNet50 but still lose to the simpler unweighted version on both. We retained them as negative controls.
