# Probability of repeating the full-curve 1NN win

Both geometric methods passed against MaxHerding on the single clean vector. For each synthetic rate the table gives the fraction of 4,096 fresh, paired annotation draws on which a method beat MaxHerding at least 14 of the 17 budgets and gained at least 0.50 percentage points on average.

| Noise condition | Uncovered-neighbor weight H | Published plain ProbCover |
|---|---:|---:|
| Symmetric 20% | 65.6% | 99.6% |
| Symmetric 30% | 57.1% | 97.9% |
| Symmetric 40% | 50.5% | 93.9% |
| Symmetric 50% | 45.6% | 88.3% |
| Asymmetric 20% | 65.0% | 99.8% |
| Asymmetric 30% | 56.2% | 98.7% |
| Asymmetric 40% | 50.6% | 95.6% |
| Asymmetric 50% | 44.4% | 90.9% |

On the official fixed human vector H gained 0.56 points and ProbCover gained 3.60 points versus MaxHerding. Both passed. This study varies only the synthetic training annotations on the original BYOL split and measures the 1NN classifier. An arm that uses observed labels to pick its next batch needs a fresh acquisition for each annotation draw. All 2,210 original paired budget differences in this analysis reproduce independently stored native 1NN scores. The output includes exact expectation, draw standard deviation, 5th/95th percentiles, strict wins and the separately reported clean/human results. [All 130 comparisons](draw_probabilities.csv) · [Statistical model](README.md).

## How much of the neural lead is already present with clean labels?

H and MaxHerding each buy the same images whether their labels are clean or noisy. For both selectors we verified the entire purchased order and the observed annotations supplied at each classifier fit. At every budget, subtract the H–Max accuracy gap on clean labels from their gap on the noisy labels. This quantity measures the extra advantage associated with changing the labels at those fixed purchases. A positive value means noise cost H less accuracy than it cost Max.

| Original classifier, 400–2,000 labels | H lead on clean | H lead under noise | Extra gain under noise | 95% interval for extra gain |
|---|---:|---:|---:|---:|
| Symmetric 20%, original | +1.04 | +0.32 | −0.72 | [−1.14, −0.29] |
| Symmetric 40%, original | +1.04 | +2.95 | +1.91 | [+1.39, +2.44] |
| CIFAR-100N, official human labels | +1.04 | +0.48 | −0.56 | [−1.07, −0.05] |
| Asymmetric 40%, original | +1.04 | +1.48 | +0.44 | [−0.13, +1.02] |
| Asymmetric 40%, fresh draw 1 | +1.04 | +1.44 | +0.40 | [−0.14, +0.94] |
| Asymmetric 40%, fresh draw 2 | +1.04 | +0.65 | −0.38 | [−0.93, +0.17] |
| Asymmetric 40%, two fresh draws averaged | +1.04 | +1.04 | +0.01 | [−0.45, +0.46] |

The two fresh draws reproduce H's clean-data advantage almost exactly on average. Against plain ProbCover, H's mean gap changes from −1.21 points on clean to +0.09 on those two noisy draws. The intervals use paired predictions on the same images, average across budgets inside each image and stratify by clean class. They condition on these realized draws and trained models. This retrospective calculation covers only selectors whose verified purchase orders stay fixed when the annotations change. [All 72 paired contrasts](native_interaction.csv) · [Calculation and membership checks](native_interaction.py)
