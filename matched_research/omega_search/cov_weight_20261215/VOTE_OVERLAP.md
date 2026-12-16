# Does a graph direction alone tell us two images are redundant?

Use the same three-radius kernel, first 100 images, batch refresh and evaluation as the original scalar discount. Change one component, the overlap used in that discount. Do not consult any labels when ordering the images. A coarse graph direction can contain several visually distinct examples. Test giving full redundancy only when both the graph and the centered features agree.

Let a = z_iᵀz_j for graph directions, b = f_iᵀf_j for centered unit features and S be the labeled indices. As before use ω_j = 1/(1 + sum over i in S of r_ij). Test these choices.

- Graph only, the archived parent. r=a².
- Features only. r=b².
- Both views. r=[a]₊[b]₊. The product is the geometric mean of the two squared positive overlaps. A direction that is similar in only one representation gets no discount if the other sees zero similarity.
- Average. r=(a²+b²)/2. This is the expected squared overlap under a fair choice of view, a weaker condition for redundancy.

For every bank all pairs of conditions must have exactly the same order but use their own annotation vectors. Freeze the paths. Require the picked rule to improve the joint ridge and 1NN training validation result against graph only on every bank to advance to MLP. Choose by the worst of the three bank means. Score all fixed orders on every noise condition and every budget with 1NN. Primary comparison is 100 through 1,400 against the strongest three original methods per bank. Also show the direct contrast against the exact graph-only parent. Under symmetric noise the expected change for two label-free policies is the clean change multiplied by 1−ρC/(C−1). This expectation does not apply to label-adaptive U-Herding. Only actual measurements go into the scorecard.

Order manifests frozen before scoring. SHA-256 b5a75bb654fffe2e217f484655aba62ca34b936d73be9d11188db6a9467a9f61 (15 clean and human paths) and 862a8e0ea04ac1d1ed5bd2fb65ab8e5c582006619053687621fd6648774ff63a (72 synthetic paths). Features only wins the validation rule with average joint gains of +0.504 BYOL, +0.405 SimCLR and +0.694 ImageNet50 over the graph-only discount. The component 1NN changes are −0.099, +0.076 and +0.422. Advance features only to MLP and check all three with 1NN.

For a noise sensitivity check, reuse exactly the 200 paired training permutations and offsets in immediate_noise.py. Validate the draws by their archived hashes. Compute the gain relative to **each** fixed label-independent reference and the best expected fixed method at each budget. Include the observed paired draw next to the expectation, retaining CIFAR-100N and clean as separate measured conditions. No synthetic U-Herding estimate enters the repeated-draw comparison. That would require reacquisition.

## Immediate timing check, specified after seeing the batch results

The average of squared overlaps had 10, 13 and 13 clean 1NN wins against the strongest original methods. Test this same overlap with the prior immediate-discount timing. Immediate vs. immediate changes one overlap function. Immediate vs. batch with average overlap changes only timing. Start with zero, exactly the same first image, then include pending selections in the discount immediately, using features alone. No annotation arrives early. Do not assume the first 100 images still agree. Lock one complete trajectory per bank, then evaluate all measured noise vectors for 1NN. This is an exploratory follow-up. No MLP claim from the timing check.

The three orders had digest 8ec8732ef6e2ce9727538a555c48c2143a318d5c53b3d69e6bebe62e8cf0da4e. After 37/42 clean 1NN wins (+0.73 points) advance immediate average to a separate exploratory MLP check on **all** budgets 100 to 1,400 for clean and human labels. Rerun even the first 100 because membership has changed. Add the identical 200-draw noise check. This decision used 1NN test results. Do not claim independent confirmation.

## Transfer to other CIFAR encoders

After the three-bank results, freeze the same immediate average rule and its original parameter settings on CIFAR-100 Barlow Twins and MoCo. Lock the two new orders before scoring. Include 1NN on clean, CIFAR-100N and the synthetic grid. The main contrast is 100–1,400 against the strongest existing reference per budget. These banks have previously been used for other methods. No released U-Herding result is available here.

The two additional orders were locked with SHA-256 5d2f591c376416dddec77a8c3cc050f23ae5fcf1fea0c1d1c08109d3391ecb5f.
