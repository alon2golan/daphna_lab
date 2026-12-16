# Does the human-label MLP signal transfer to symmetric noise?

Freeze this small check before scoring new orders. Confidence share gained 0.55 points over its calibrated parent on human-labeled CIFAR across 28 MLP checkpoints. Test the identical two rules and parameters under the two endpoints of the symmetric-noise range. Reuse the same seed-zero synthetic assignments and train/test splits on BYOL CIFAR-100, SimCLR CIFAR-100 and BYOL ImageNet50. Include the fixed human evaluation separately for both CIFAR banks. Reuse the verified human acquisition prefixes and matched classifier fits wherever available.

Lock both acquisition orders to 1,400 at each noise level. Primary endpoint is 300-epoch MLP on the existing 400, 800 and 1,400 checkpoint grid. Secondary endpoint is 1NN at 100 through 1,400 in steps of 100. Use the matched calibrated parent, MaxHerding, full-pool and published U-Herding, ordinary and fixed-radius ProbCover. Use the strongest available per checkpoint, including earlier radius controls. Check membership, labels and budget on reusing a fit. This is a screen on known data with one draw. Require a win over the parent in both noise levels on all three banks, and at least two wins out of three over the strongest reference in every bank-rate combination, before expanding this rule to further rates.

## Separate follow-up on class predictions

After the human MLP readout for Class pair (22/28 wins over strongest, +0.71 pp) and Winner only (17/28, +0.84 pp), test these two unchanged arms on exactly the same six symmetric conditions. Use the same parent, an independent lock, the same two evaluation grids and the same advancement criterion per rule. Decided after the Confidence share synthetic 1NN results, before these two synthetic orders. Keep the fixed human comparisons separate and verify their memberships before reuse.

The released U-Herding audit identified one divergence. On ImageNet50 with 50% noise the verified replay departs from the archived order at 800 labels, as recorded in its original certificate. For 1NN include both the archive and the replay in the strongest comparator. For CPU MLP at 800 and 1,400 use the released replay explicitly. Do not splice in a GPU score. This limits comparability to the historical report. The replay and archive agree on the other 105 prefixes in this two-rate and human check.

## Result

Each entry gives strict wins and average gain in percentage points. Equal weight for each dataset, noise rate and budget. The MLP used 400, 800 and 1,400 labels on three banks at two synthetic noise rates, giving 18 comparisons. Best U uses the stronger full-pool and released-sampling control. Best ProbCover uses both radii where they differ. Best of three takes the strongest family at each checkpoint.

| MLP selector | Calibrated parent | MaxHerding | Best U | Best ProbCover | Best of three |
|---|---|---|---|---|---|
| Confidence share | 12/18 +0.34 | 17/18 +2.07 | 11/18 +0.95 | 12/18 +0.21 | 7/18 −0.15 |
| Class pair | 14/18 +0.63 | 18/18 +2.35 | 14/18 +1.24 | 14/18 +0.50 | 10/18 +0.14 |
| Winner only | 15/18 +0.70 | 17/18 +2.43 | 13/18 +1.31 | 12/18 +0.58 | 8/18 +0.22 |

| Class pair vs strongest | 20% MLP | 50% MLP | 20% 1NN | 50% 1NN |
|---|---|---|---|---|
| CIFAR-100 BYOL | 2/3 +0.11 | 2/3 −0.15 | 2/14 −1.27 | 1/14 −1.31 |
| CIFAR-100 SimCLR | 3/3 +1.27 | 1/3 −0.28 | 14/14 +1.08 | 1/14 −0.55 |
| ImageNet50 BYOL | 0/3 −0.47 | 2/3 +0.35 | 5/14 −0.30 | 13/14 +0.94 |

The best control changes by budget and bank. Class pair helps the MLP compared with each family separately, but only 10 wins occur simultaneously. The effect against the strongest drops to 36/84 and −0.24 with 1NN. Winner only wins 37/84 and averages −0.15 with 1NN, including 13/14 and +1.69 on ImageNet50 at 50%. Confidence share wins 30/84 with a −0.31 average. No new rule passed the prespecified gate. We did not expand these variants to 30%, 40% or asymmetric noise. These correlated checkpoints come from one draw. No universal acquisition result is established. See [the separate human-label results](SCARCE.md).

## Reproduce

Use the training setup from [the parent study](SCARCE.md). The code checks the original full label vectors before taking eligible subsets. The CPU fit cache requires identical ordered image and label digests, seed, annotation vector and budget. The archived U-Herding comparison is recorded in noisy_share_audit.csv alongside the replay measurements.

    python scarce_noise.py refs
    for b in byol simclr imagenet50
    do
        for c in sym20 sym50
        do
            python scarce_noise.py generate "$b" "$c"
        done
    done
    python scarce_noise.py lock
    python scarce_noise.py score
    for b in byol simclr imagenet50
    do
        for m in pc published calibrated confidence
        do
            python scarce_noise.py fit "$b" "$m"
        done
        for c in sym20 sym50
        do
            python class_pair.py "$b" "$c"
        done
    done
    python scarce_noise.py report
    python scarce_noise.py pair_lock
    python scarce_noise.py pair_score
    for b in byol simclr imagenet50
    do
        for m in pair winner
        do
            python scarce_noise.py fit "$b" "$m"
        done
    done
    python scarce_noise.py pair_report
    python test_scarce.py
    python ../../../vast_herding_dashboard_20261120/test_scarce_panel.py

The two order-lock hashes are 9aa10e474b040381077743171540c250f6f1c7fcb0ac4c2646d36ed885cf60ae and 5c55556b5b203bf66496c63e0d9bed90df9fd851896c78e1b69936b59c898932.
