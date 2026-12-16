# Can feature uncertainty preserve geographic coverage?

The feature vote bound improved clean 1NN over the three reference families on ImageNet50 and SimCLR. It lost sharply on CIFAR-100 BYOL. In the earliest ImageNet50 MLP fits it looked promising. This is an exploratory second step, chosen with those results in view.

Keep the first 100, kernel, updates and classification fixed. Let m be total previous graph-direction support, a=1/(1+m) the original batch discount, u=v/(v+d²) the feature vote bound. Three combinations use only these two inputs. Compare each to both parents.

1. **Discount times uncertainty** (primary) uses a u. Interpret the baseline as the value of extra coverage and scale it down when the existing class lead is stable.
2. **Bounded boost** uses a(1+u), so an uncertain target can at most double its underlying vote.
3. **Added evidence** uses 1/(1+m+d²/v) = u/(1+mu). This combines graph support and the effective gap as two additive counts. No independence of these sources is claimed.

Use the identical five pilot conditions and held-out training validation comparisons as the first study. Select the candidate maximizing the worst combined 1NN and linear gain vs. the original scalar, with all banks equal. Check the top candidate with MLP if it improves validation on all three banks jointly per bank. Report all 1NN measures. No new synthesis of per-bank winner curves.

The 15-order manifest was locked under SHA-256 c07a1a539edbabe9a713103778776e87af08b16fccfb52cd71be77b04350906b. Before new test scores, the product was best on all three joint validation comparisons (+0.384, +0.591, +0.737 in BYOL, SimCLR, ImageNet50 order). Shortlist it for the full paired 300-epoch head through 1,400 on the three banks. The same CIFAR-100N pairs are included.

Extend the shortlisted product to symmetric and asymmetric 20–50% on all five banks, plus clean and fixed CIFAR-100N on the other two banks. The product had 8/14, 13/14 and 13/14 main clean 1NN wins on the three priority banks and positive early MLP results. Hold the rule fixed across the grid. These are exploratory extensions.

The transfer manifests for the four additional clean and human histories and the 40 synthetic histories were locked before scoring. SHA-256 values are 838dfd71cfb19a386650f07b3297da04624eb4c2584435372b675e50acf8dc8f and 739c51594784a53f6872864d784e70820ddcb35601123b16c37ca1534eb3aa5a.

## Follow-up checks

The full-grid 1NN extension gave 12/14 clean wins on MoCo and only 5/14 on Barlow Twins. Fit the same unchanged MLP on both additional banks for the product, clean and fixed human. Check the full product weight as a single replacement in unmodified MaxHerding and tuned ProbCover at the same scopes as the feature-only transfer. This extension checks whether the uncertainty multiplier is enough for a result on its own. It is exploratory.

The feature-only synthetic screen showed inconsistent early MLP gains. Test the product on exactly the same symmetric 20% and 50% checkpoints at 400, 800 and 1,400. Recheck human memberships and scores in each CIFAR pairing. This is a screen over two endpoint rates.

The paired product transfers were frozen with manifest SHA-256 45d68efed5d52b23893807e6d7b73c399920edaa5f58ea1f94c97e731929f5de.
