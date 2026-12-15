# Protected VAST on the existing classifier histories

Reuse the exact observed labels and selected rows for each classifier. NPC supplies the retained rows of the current AUM mask. Only the classifier changes. The graph uses the author's training pool with validation features but no validation evidence. Training excludes the validation examples. The protected variant fixes the original labels, propagates for up to 50 iterations with early stopping, then uses the original soft-label admission and 300-epoch student. The validation split selects the epoch. Test images enter only evaluation. The CPU runs use zero loader workers, seed 0 and the pinned source in inputs.py. Numerical identity with a GPU training run is not assumed.

The worker uses checked() from the long grid to check clean labels and the official fixed CIFAR-100N vector before subsetting. Every condition has the same draw across classifiers. The separate random human control is retained in the export. The original random dashboard view is clean CIFAR-100 BYOL only.

The 4,227 scheduled cells include 52 early clean fits, 3,589 other ready fits and 586 awaiting U-Herding or NPC histories. This includes all 36 budgets where defined. The ImageNet50 asymmetric 50% NPC history has no retained labels at 1,600 and is truncated at 1,500. Any further empty upstream subsets are explicitly skipped. Missing scores stay empty. Points appear only once both the selection history and the classifier result are verified.

## Phoenix

Use the existing neighbour_10000_20261215 and classifier_grid_20261212 data and the itai_classifier_20261215 directory. Generate roster.csv locally with roster.py. The submitted schedule is frozen in schedule.json. Copy the scripts and these two files into the Phoenix experiment directory. Use launch.sh to build graphs (inputs 0-2), verify selections (run_cells 0-2 with verify), run the clean startup group (run_cells 0-51 with warm) and then submit_grid.sh. Wait for graph initialization before fitting. The submission lock prevents duplicate arrays and each fit writes atomically.

The December 15 submission used graph 32970179, verification 32970249, early fits 32970250, ImageNet50 recheck 32970300, ImageNet50 early retry 32970301 and main arrays 32970327 through 32970331. The retry covered the graph initialization race. The delayed arrays use the matched acquisition stage and task index as their dependency.

## Dashboard

Run classifier_sync.py in the dashboard directory with the existing gateway connection. It reads export_scores.py on Phoenix, verifies identities and refuses to remove or alter completed results. To opt into read-only refresh on the local dashboard, place an empty .classifier_phoenix marker beside classifier_sync.py. The main classifier page checks for new results every three minutes while open. If the connection is offline, the last snapshot stays in place. No experiment submission occurs in the app. The CSV is a snapshot of completed fits. The full schedule is a plan, not a list of completed scores.
