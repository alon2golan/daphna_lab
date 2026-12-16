"""Only evaluate trajectories that have been frozen in mix_lock.csv."""
import pandas as pd
import sys
from pool_radius_score import run,summarize,FIXED,HERE
from radius_mixture import TESTS

if __name__=='__main__':
    for b in sys.argv[1:]:
        if b=='report':
            frame=pd.concat([pd.read_csv(HERE/f'mix_scores_{bank}.csv') for bank in FIXED],ignore_index=True)
            summarize('mix',frame,TESTS)
        else:
            run(b,'mix',TESTS,'mix_orders','mix_scores')
