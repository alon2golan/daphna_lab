"""Check the job matrix against the saved original CLI without accessing any test scores."""
from plan import TASKS, ARMS, REFERENCE, BUDGETS, HERE, CONDITIONS, settings
import json


def verify():
    source=json.loads((HERE.parents[1]/'imagenet50'/'manifest.json').read_text())['source_cli']
    assert len(set(TASKS))==len(TASKS)==25
    assert len(BUDGETS)==36 and BUDGETS[0]==100 and BUDGETS[-1]==10000
    for arm,c in TASKS:
        ref=ARMS['aum85'] if arm=='cv85' else REFERENCE
        assert sum(a!=b for a,b in zip(ARMS[arm],ref))==1
        args=settings(source[c],arm,'dry.yaml')
        assert args.count('--use_noise_dropout')==int(arm=='drop65')
        assert args[args.index('--lnl')+1]==('cv' if arm.startswith('cv') else 'aum')
        assert args[args.index('--initial_delta')+1]==('0.85' if arm.endswith('85') else '0.65')
        assert args[args.index('--num_episodes')+1]=='100'
    assert len(CONDITIONS)==5
    print('Verified 25 one-change comparisons across 36 budgets.')


if __name__=='__main__':
    verify()
