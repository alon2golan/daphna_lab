# Fresh full-pool SimCLR run

Completed on December 12. All 30 trajectories and 390 batch certificates passed verification. The native and 1NN results, original U replay hashes, per-setting decisions and retrospective graph diagnostics are linked in the [finished report](RESULTS.md).

The study uses the archived 45,000 eligible rows in /private/tmp/gv-full-simclr-20261211 and its independent synthetic annotation draw 2026121203. The official human labels use their fixed annotation vector. The worktree stores selected local rows, original training row IDs and observed labels after every 100-image batch in `orders/`. Each fitting round has a certificate in `rounds/`. Original U-Herding replay orders go in `u_replay/`.

Launch or resume from this directory with `bash run.sh` after a previous launcher has exited. It uses three disjoint case groups and a shared evaluator. Groups a, b and c log to `/private/tmp/peer-margin-fresh-simclr-20261212/{a,b,c}.log`. The evaluator logs to `score.log` in the same directory. Each group acquires both candidates, then replays every original U selection to 1,400. Captured calibrated predictions are keyed by the ordered labeled history, labels, bank, graph, classifier and experiment source. Partial results are atomically preserved.

`accuracy.csv` contains the candidate scores already measured. `paired.csv` and `summary.csv` update as evaluations arrive. Success produces 20 complete candidate orders, ten complete original U replays, 80 native MLP and 280 1NN cells. Final verification emits `RESULTS.md`, `regimes.csv`, `gates.csv`, and cohort diagnostics computed after acquisition. Both selectors use the [frozen protocol](../PROTOCOL.md).
