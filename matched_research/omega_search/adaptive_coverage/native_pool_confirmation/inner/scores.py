"""Pair the follow-up inner placements to the original five native 40k arms."""
import argparse
import sys
from pathlib import Path

import pandas as pd

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from summarize import PRIMARY,summarize

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--partial',action='store_true')
    args=parser.parse_args()
    pair=pd.concat([pd.read_csv(HERE/'accuracy.csv'),pd.read_csv(HERE.parent/'accuracy.csv')],ignore_index=True)
    result=summarize(pair,args.partial,{'inner_bootstrap_support':(*PRIMARY,'uncovered_support','outer_bootstrap_support')})
    if result.empty:
        raise SystemExit('No complete six-arm pairing yet')
    result.to_csv(HERE/'summary.csv',index=False,float_format='%.5f')
