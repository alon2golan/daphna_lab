# Does the result survive a radius fixed for the reference?

Use the immediate selector with exactly one ball and the conventional weight. For both predefined radius schedules, rebuild ordinary coverage, its shared-vote version and its discounted version. Report all banks even if only one radius changes.

* Validation picks each bank's radius once from the earlier ordinary ProbCover validation results, before the timing study. It needs external clean labels. This schedule moves BYOL and MoCo to 0.625.
* Finer picks the ordinary ProbCover radius maximizing average clean 1NN test accuracy over the 14 budgets. This is only a sensitivity check. It moves MoCo to 0.625 and ImageNet50 to 0.825.

Each choice applies to all conditions and budgets for the bank. The grids and historical results have been seen. The validation and finer arms must tie the historical immediate order where the radii coincide, and the undiscounted orders must reproduce the fixed grid. Keep the original annotations, steps and clean test evaluation. Include all 20 checkpoints.

Before test scoring, the manifest SHA-256 was f336cdd36dad4d7c14e554877e11561d65ed6f4bfe7268113510cc88456eadcd.
