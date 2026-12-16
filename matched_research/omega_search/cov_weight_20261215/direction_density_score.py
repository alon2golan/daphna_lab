"""Reconstruct both controls and the relative occupancy variant on all locked conditions."""
import sys
import pandas as pd
from direction_density import TESTS
from pool_radius_score import run,summarize,FIXED,HERE

if __name__=='__main__':
    for b in sys.argv[1:]:
        if b=='report':
            raw=pd.concat([pd.read_csv(HERE/f'density_scores_{bank}.csv') for bank in FIXED],ignore_index=True)
            summarize('density',raw,TESTS)
        else:run(b,'density',TESTS,'density_orders','density_scores')
