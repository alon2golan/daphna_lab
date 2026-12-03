# Stop valuing already represented targets

The square-root degree pilot motivated one follow-up, specified before computing these new trajectories or scoring them. The existing fitted 300-epoch MLP is the primary measure. Keep the full original 45,000-row pool, first 100, Gaussian kernel, greedy selection, all purchased observations, classifier, budgets, seeds and noise draws. Evaluate the full clean and synthetic grids plus the separately aligned official CIFAR-100N human vector. Use the same 17-budget win and effect thresholds as the parent study.

At the start of every batch, mark a target open when no already bought image lies within its original ProbCover radius of 0.65. The original graph includes self edges. Give an open target weight one in the gate-only arm and square root of its neighborhood size in the combined arm. All other target weights are zero until the next batch. Update Gaussian coverage after every pick as usual. If the entire pool is radius-covered, revert to the respective ungated base weight. The method can select an image in a covered region if it improves Gaussian coverage of open targets.

| | Without radius gate | With radius gate |
|---|---|---|
| Each target starts at one | MaxHerding | Open targets |
| Each target starts at square-root degree | Square-root radius degree | Square-root degree on open targets |

For an ideal exact-distance graph, let c be the current maximum Gaussian similarity at a target, and let τ be the Gaussian similarity at the fixed radius. The gate is the slope of min(c, τ) away from τ. A target already above τ has zero marginal value under this capped utility. We use the original strict-radius graph to resolve boundary cases. The slope is fixed for one batch, so this is a local approximation, with the native Gaussian greedy objective preserved. The four arms test target density, saturation, and whether their combination adds value to either change alone.
