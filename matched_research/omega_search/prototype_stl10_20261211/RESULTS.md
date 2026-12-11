# STL-10 SimCLR transfer

The four-budget screen passed symmetric noise at 20%, 30%, 40% and 50% in both independently generated draws. At budgets 100, 400, 800 and 1,400, the local-covariance class prototype won every noisy checkpoint against the per-budget strongest original comparator. Gains ranged from 1.63 to 2.71 percentage points when averaged within each noise rate and draw. On clean labels it won 1/4 and averaged −1.83 points.

The strongest opponent in 31/32 noisy cells was SimpleShot using exactly the same official MaxHerding choices. Released adaptive U-Herding with its native classifier supplied the remaining maximum. Local covariance relative to the matched global-covariance prototype averaged −0.18, +0.84, +1.96 and +3.62 points across both draws at 20%, 30%, 40% and 50%, respectively. The noisy head improvement over existing references and the incremental benefit of local geometry are separate questions.

The native classification controls trained on every observed label for 300 epochs and used the prespecified final checkpoint. The original NPC release has no STL-10 configuration. These results cover the official 5,000 labelable training images and 8,000 test images. They use a single frozen pretrained encoder and fit seed, with two distinct noise realizations.
