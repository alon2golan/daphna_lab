# Is the closest label questionable throughout its region?

Freeze before scoring. The parent is closer-only disagreement with raw normalized prototypes. At the start of a batch, assign every training image to its nearest labeled image. The region C_i of labeled image i consists of those assigned to i. Predict each image's class by its closest unit mean of the labeled features of a class. Let a_i be the observed label of representative i. Let q_i be the fractions of prototype predictions in its region. Count each training image exactly once. The class predictions use the current labeled prefix only. No corruption rate, corruption type, class ordering, validation features or hidden labels enter acquisition.

For target j with representative i, write d_j for the fraction of its 13 nearest peers whose provisional classes disagree with a_i. Original weight d_j. Change only the weight.

* Region disagreement = 1 - q_i(a_i). This estimates the fraction of the representative's whole region for which its label appears wrong. Each eligible image in a larger region still gets one vote.
* Region and local = d_j times (1 - q_i(a_i)). This asks for evidence at both scales. Under independent draws from the local neighbors and the region it is the chance both contradict the current label.
* Region rival = max_c q_i(c) - q_i(a_i). A diffuse region contributes little without one strong alternative.
* Region fallback = use d_j only if the most common prediction in the region strictly beats the current label. Otherwise use one vote when uncovered and zero when covered.

Use integer weights rounded to 1e-5. Keep the ProbCover first 100, original 0.65 CIFAR balls, 0.85 ImageNet50 balls, only strictly closer candidates, one claim per target per batch and the exact raw 1NN readout with all labels. Compare the same seed, eligible rows, original noise vectors and original 100–1,400 budgets in hundreds and secondary curves to 2,000. Include both CIFAR banks with the checked fixed human vector separately. Check clean, symmetric and asymmetric 20–50%. In addition to the parent, compare ProbCover, MaxHerding, the two U-Herding protocols and NPC. Exploratory under one original seed and previously inspected radii. Look for a consistent gain on multiple noise draws. Keep the 12/14 and half-point criterion for every bank and rate.
