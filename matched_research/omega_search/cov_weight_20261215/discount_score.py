"""Recover matched scores from locked discount orders, and independently check both parents."""
import sys
import pandas as pd
from discount_sweep import TESTS
from pool_radius_score import run,summarize,FIXED,HERE,KEY

def report():
    raw=pd.concat([pd.read_csv(HERE/f'discount_scores_{b}.csv') for b in FIXED],ignore_index=True)
    mix=pd.read_csv(HERE/'mix_raw.csv').query('geometry=="average3" and method!="scalar"')
    parents=raw[raw.method.ne('scalar')]
    assert len(parents)==len(TESTS)*len(mix)
    assert len(parents.merge(mix.drop(columns='geometry'),validate='many_to_one'))==len(parents)
    summarize('discount_sweep',raw,TESTS)

if __name__=='__main__':
    for b in sys.argv[1:]:
        if b=='report':report()
        else:run(b,'discount',TESTS,'discount_orders','discount_scores')
