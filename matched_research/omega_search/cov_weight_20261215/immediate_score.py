"""Reconstruct both controls and the immediate variant on all locked conditions."""
import sys
import pandas as pd
from immediate import TESTS
from pool_radius_score import run,summarize,FIXED,HERE

if __name__=='__main__':
    for b in sys.argv[1:]:
        if b=='report':
            raw=pd.concat([pd.read_csv(HERE/f'immediate_scores_{bank}.csv') for bank in FIXED],ignore_index=True)
            summarize('immediate',raw,TESTS)
        else:run(b,'immediate',TESTS,'immediate_orders','immediate_scores')
