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
