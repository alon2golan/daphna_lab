# Conditional confirmation after the asymmetric-40 screen

Before generating new outcomes, freeze both new noise seeds (20261231 and 20270101), the full 45,000-row acquisition pool, seed-zero trainer, features, classifiers, original asymmetric transition and acquisition rule. The arm adds one factor to the lab U-Herding margin weight: multiply by one plus conditional bootstrap nearest-label disagreement. The synthetic draw changes the observed training annotations only. The fixed human CIFAR-100N comparison from the main experiment is shown once separately. Synthetic results selected this noise rate in the original screen.

The primary endpoint is native MLP mean paired gain at all seventeen budgets from 400 to 2,000. To pass, the product must gain strictly more than 0.5 percentage points **and** win at least 9/17 budgets against *each* of MaxHerding, the lab's fixed-bandwidth U-Herding, and original 1+u on *each* fresh draw. Base neighbor JS, 1NN, budget-by-budget curves and human results are secondary. All arms use every purchased label and the same 300-epoch native MLP pipeline. Both 1NN and MLP use all 10,000 clean test examples. Conditions or reference pairs cannot substitute for a failed primary comparison.

First reproduce the original seed-zero asymmetric vector and exact transition. Generate and hash each new full training vector using the original generator, and store both its observed vector and transition in a dedicated draw directory. Only initial geometry and the uniform sequence can be shared across draws. U-Herding calibrates from that draw's own observed labels. At 100 purchases the product reuses the verified U-Herding margin for the same draw, identical acquired row order and identical observations. Every later calibration uses the product's own observed history. The original trainer stores the fit seed as zero; `noise_draw` and `annotation_sha256` identify the actual observed annotation vector in the final export. Pinned human labels are checked against the clean full training bank before applying any pool indices.


The original generator produced a 39.842% realized flip rate on draw 20261231 (full NPY SHA-256 f4a1308fe675454659d29c4c0f0420cba7901d130a7d38a097843a39e7b660bc) and 39.916% on 20270101 (c05b750b865f70a486ebbaf719fccbcb4f72159b1235e437c90487df57d04143). The training seed and pool ordering are fixed at zero in both. The synthetic channel uses the archived CIFAR-100 superclass transition. Multiple budgets along each trajectory share data and acquisitions.

To reproduce, place this directory's `validate.py` and `job.sh` at the cluster STUDY path in the script, with the existing `native.py`, `original_bootstrap.py` and `snapshot_io.py` on PYTHONPATH. Run `bash job.sh prepare`, submit job.sh tasks 0–9 as an array and run `bash job.sh collect` after completion. Tasks 1 and 6 use the first margin file from tasks 0 and 5, respectively, for their own draw and wait for that specific file. Export 20261231/native.csv and 20270101/native.csv as 20261231.csv and 20270101.csv; then run `python collect.py DIRECTORY` in the worktree. A final exact equality test compares the saved first product to the elementwise product of the two same-draw reference weight vectors.

At budget 100 on the fixed human evaluation, the previously recorded product arm gives 31.42% MLP accuracy and the four references give 31.41%, a difference of one test image. The ordered purchased-label history hash is identical for all five and their 1NN accuracy is exactly 31.53%. Those independently fitted values are retained as recorded. The scored window starts at 400. Both new draws use a shared cached classifier fit at budget 100 within each draw.

## Confirmation outcome

The product failed the prespecified neural criterion on each fresh draw. It lost to MaxHerding on both draws, averaging −0.64 points across the 34 pairs. The previously screened asymmetric-40 gain does not replicate. All 200 fresh classifier checkpoints and 1NN readouts finished. The fixed human condition is reported once in the exported data.

Each cell gives mean product-minus-reference percentage points, followed by strict budget wins out of 17.

| Noise draw | Evaluator | MaxHerding | Lab U-Herding | Original 1+u | Base JS |
|---|---|---:|---:|---:|---:|
| 20261231 | MLP | −0.43 (7) | +0.19 (11) | +0.07 (10) | +0.67 (14) |
| 20270101 | MLP | −0.84 (3) | −0.34 (5) | −0.47 (4) | −0.37 (5) |
| 20261231 | Cosine 1NN | +0.06 (10) | +0.45 (14) | +0.29 (13) | +0.64 (13) |
| 20270101 | Cosine 1NN | +0.30 (13) | +0.38 (14) | +0.16 (12) | +0.56 (15) |
| Fixed human (reused) | MLP | +0.28 (12) | −0.46 (4) | −0.17 (8) | −0.18 (6) |
| Fixed human (reused) | Cosine 1NN | +0.32 (15) | +0.59 (15) | −0.23 (2) | +0.46 (14) |
