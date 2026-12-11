# ImageNet50 local logit margin variation

Frozen before scoring. Test clean and symmetric 20%, 30%, 40%, 50% at 200, 400, 800 and 1,400 labels. Replay the original U-Herding prefix and its next 100 choices exactly before replacing only the weight for the final 100. Use the same observed labels, deterministic ties, 50-class classifier and native MLP/1NN readouts.

For target j, fix its two most probable classes a and b (lower index breaks ties). Let g be logit[a] − logit[b]. Let N consist of its five closest OTHER eligible training embeddings by the original Gaussian kernel. Kernel ties go to lower eligible row index. For each t in N compute g_t using j's same two classes, even if t predicts something else. Set s² = mean((g_t−g)²) and omega = s²/(s²+g²). Set omega=1 when g=0 and omega=0 when s²=0 and g is positive. Compute this directly on float64-cast original logits; common softmax temperature cancels and no artificial denominator floor is needed.

Under a working local perturbation model with equally likely positive and negative neighbor contrasts, Cantelli's one-sided inequality bounds the probability of crossing the class margin. This is a geometric weighting heuristic. It does not supply a calibrated error probability.

Primary metric is MLP accuracy in percentage points. A setting passes when its mean gain over U-Herding is at least 0.5 points and at least three of four budgets improve strictly. Advance only when clean passes or at least three of four symmetric rates pass, and the mean gain over the best published reference on that same regime is positive. For symmetric, average all four rates for this latter comparison. Compute best published reference conservatively per cell across U-Herding, MaxHerding, ProbCover, NPC and weighted NPC. Report 1NN separately, without substituting it for the MLP gate.

A project-source search for Cantelli weighting, local logit/gap variation and margin variance found no previous run of this exact rule. Existing disagreement and likelihood-margin methods used different inputs. The shuffled-weight null is reserved for a later follow-up if the primary mechanism gate passes.
