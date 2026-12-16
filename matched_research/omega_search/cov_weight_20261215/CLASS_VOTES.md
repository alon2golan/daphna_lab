# Should two contradictory examples count as two representatives?

The original three-ball discount lost on ImageNet50 with a fitted MLP. A retrospective audit of the previously archived selections (class_audit.py) shows they have very pure neighborhoods. Between 300 and 1,400, 91.5% of the 13 nearest other images of the latest 100 selected have the same true class as the selected image, compared with 66.0% for full-pool U-Herding. The corresponding CIFAR numbers also differ. These diagnostics do not identify a cause. Do not use the audit truth in acquisition.

## Protocol before the new scores

Take the three existing balls and unchanged graph-shared kernel. The control is **Three radii · batch**. Use its exact first 100 and only refresh between batches. Let a_jc be the sum of squared graph cosines between target j and labeled images with observed class c. Write m = sum over c, h the largest class mass and s the runner-up. The control gives 1/(1+m). Test a single change, how a target turns those same votes into a weight.

* **Leading class** uses 1/(1+h). One supported class is enough for partial coverage.
* **Lead over runner-up** uses 1/(1+h−s). Treat opposing votes as cancellations. This is the primary candidate.
* **Disagreeing share** uses (1+m−h)/(1+m). This equals a smoothed probability that a vote disagrees with the winner, counting one extra potentially disagreeing vote. When all votes agree, all rules reduce to the same weight.

For the pilot, hold the first 100 fixed. Generate the clean and human orders on all five feature banks using the verified label vectors, then score the 14 budgets on the validation split. Shortlist by clean validation transfer, considering both 1NN and cosine class prototypes and emphasizing the three focus banks. Freeze the neural checks and extra conditions before measuring the new test accuracies. Validation labels are used for research decisions. The test set has also been inspected in earlier work. Use paired test scores for every pilot even if it loses. Never combine whichever rule won each budget.

Pilot selection digest d9db23e76f995f6491374141274c522f17941fff66ebdd0d20f5272ab3d0ed15. Before reading new test scores, the clean validation gain over the scalar control on BYOL / SimCLR / ImageNet50 was −0.60 / −0.49 / −0.13 for lead, −0.16 / −0.14 / +0.27 for leading, −0.39 / −0.01 / +0.18 for tail on 1NN. Prototype gains were +0.41 / +0.37 / +0.96, +0.33 / +0.48 / +0.73, +0.54 / +0.52 / +0.79 respectively. This diagnostic can be misleading for MLP. Freeze the lead and leading arms for paired MLP and synthetic checks. Tail remains a clean and official human 1NN pilot. MLP control arms are batch scalar, unit, ordinary three-ball, fixed ProbCover, MaxHerding and classifier-based full-pool U-Herding. Include immediate as the previous best comparison. All MLP checks use the 300-epoch CPU protocol on clean and CIFAR-100N with all 14 budgets. Exact first-batch scores are reusable after membership and order verification.

Before scoring, the 160 synthetic selection histories were locked in cv_extra_lock.csv with SHA-256 fe918727580d0c4dd7e722e6ee4abf60723d1d85944edb016eea76be9bc38774.
