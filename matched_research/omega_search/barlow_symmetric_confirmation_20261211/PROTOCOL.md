# Independent symmetric-noise draws on CIFAR-100 with Barlow Twins features

Freeze the two discovery candidates, inner and outer bootstrap support. Keep the original 45,000 eligible images, Gaussian bandwidth, strict 0.65 neighbor graph, first batch per method, 100-image acquisition batches and seed-zero 300-epoch native MLP. The test set uses the 10,000 original clean labels. Compare all methods at the same annotation budget and training annotation hash. Report cosine 1NN separately.

Use the original symmetric-noise generator on all 50,000 training labels with seeds 1 and 2. Reproduce the four original seed-zero vectors before generating any new vector. Exactly 10,000, 15,000, 20,000 and 25,000 labels must change at the respective 20%, 30%, 40% and 50% rates. Every method and budget in a seed/rate cell sees the same vector. The two seeds change the annotation draw only. The fixed official CIFAR-100N human-label vector and clean labels are distinct secondary anchors shared across both draws. Verify the full bank labels against the official clean vector before indexing. Use each method's existing anchor fits when the classifier and order are unchanged.

Controls are full-pool unit-weight MaxHerding, original Barlow classifier-margin U-Herding, original fixed-radius ProbCover and separately scheduled calibrated-radius ProbCover. Reuse only the geometry-only MaxHerding and ProbCover histories across draws. Rerun both support arms and classifier-based U-Herding on the new labels.

Pilot budgets are 100, 400, 800 and 1,400. Primary domain is symmetric 40% and 50%, nominated before any fresh scores. For the family claim, use the worse of the two candidate MLP accuracies against the best of all four controls in each matched cell. Require at least three positive differences out of four and a mean advantage of 0.5 percentage points or more for each heavy rate on each independent draw before advancing the family to 100–1,400 in steps of 100. Apply the same rule separately to each individual candidate to distinguish an individually qualifying result from a joint success. Show every rate, draw, candidate, control and individual contrast, including clean and human anchors. Until the calibrated control is present, the four-reference decision is pending. No full-budget fits are launched in advance of the gate.

The classifier's unchanged preparation metadata writes its historical seed field as zero. The actual training annotations come from the saved ordered observed-label vector. The per-draw plan and annotations.json identify the generator seed and SHA-256 of the full vector. The collector independently recomputes each fit membership key from row IDs and observed labels at every budget.

An independent CPU cosine 1NN readout (job 32908777) reproduced all 120 originally archived comparison scores at the four pilot budgets. The first fresh readout compares the weaker hybrid member to the strongest of MaxHerding, fixed-radius ProbCover and calibrated ProbCover on the same budget. Fresh classifier U-Herding was still selecting labels, so these three-reference gaps are upper bounds on the four-reference gaps. The native MLP gate remains separate.

| Symmetric rate | Original draw | Fresh draw 1 | Fresh draw 2 |
|---|---:|---:|---:|
| 40% | 3/4, +1.07 pp | 0/4, −3.99 pp | 1/4, −0.70 pp |
| 50% | 3/4, +0.71 pp | 0/4, −3.65 pp | 2/4, −0.79 pp |

Each cell reports joint strict wins and the mean paired difference. The 1NN evidence fails to reproduce the discovery pattern on either new draw. Each method was given exactly the same full annotation vector within a draw and rate.
