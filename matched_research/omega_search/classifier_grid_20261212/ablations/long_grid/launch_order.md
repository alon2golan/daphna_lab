# Launch order

Each command runs in the dedicated Phoenix directory. The original frozen ablation worker and input files are in the parent lab study named in common.py. The simulation checks hashes before projecting eligible rows. These commands show the consolidated launch with the corrected scripts.

```sh
bash submit.sh acquire 0-2 static
bash submit.sh acquire 5-29:3 margin
bash submit.sh acquire 3,4,6,7,9,10,12,13,15,16,18,19,21,22,24,25,27,28,30,31%12 marginC
bash submit.sh preflight 0 panelpreflight
```

After the static orders are ready, submit the original 310 settings and the 182 controlled settings.

```sh
bash submit.sh longer 0-17 child child
bash submit.sh longer 0-44%14 sweep sweep
bash submit.sh longer 0-23%9 alt alt
bash submit.sh longer 0-8 rep rep
bash submit.sh longer 0-35%10 pool pool
bash submit.sh benchmark 0-28%10 panelstatic static
DEP=$(cat logs/margin.id) bash submit.sh benchmark 5-29:3%5 panelImage uherding
DEP=$(cat logs/marginC.id) bash submit.sh benchmark 3,4,6,7,9,10,12,13,15,16,18,19,21,22,24,25,27,28,30,31%6 panelC uherding
bash launch_native.sh
bash launch_npc.sh
```

After the six child grids per feature bank are ready, run lock_followup.py locally before inspecting test scores and upload winners.json. The weight schedule is exploratory.

```sh
bash submit.sh verify_leaders 0-5 validate
bash submit.sh fusion 0-35%10 fusecheck0 0
bash submit.sh fusion 0-35%6 fusecheck1 1
bash submit.sh fusion 0-35%6 fusecheck2 2
```

Slurm aftercorr binds each long classifier evaluation to the corresponding completed acquisition task. For a new run, adjust the cluster paths and destination in the refresh helper. Run replay_long.py against the aligned lab cache for the independent check.
