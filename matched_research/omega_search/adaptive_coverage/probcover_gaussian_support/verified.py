"""Read fully completed five-budget native trajectories against the saved 20-budget replay."""
import csv
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parent
BUDGETS=(400,800,1200,1600,2000)


def rows():
    plan=json.loads((ROOT/'plan.json').read_text())
    if plan['seed']!=0 or plan['epochs']!=300 or plan['test_count']!=10000:
        raise ValueError('Native evaluation settings changed')
    with (ROOT/'one_nn.csv').open() as s:
        replay={(r['method'],r['condition'],int(r['budget'])):r for r in csv.DictReader(s)}
    result=[]
    for task in plan['tasks']:
        c,arm=task['condition'],task['method']
        paths=[ROOT/'trajectories'/task['id']/f'budget_{b:04d}'/'metrics.json' for b in BUDGETS]
        if not all(f.is_file() for f in paths):
            continue
        for b,f in zip(BUDGETS,paths):
            m=json.loads(f.read_text());v=replay[(arm,c,b)]
            if ((m['id'],m['condition'],m['method'],m['annotation_budget'],m['full_test_count'],m['membership_key'])
                    !=(task['id'],c,arm,b,10000,v['membership_key']) or abs(float(v['one_nn'])-m['accuracy_1nn_percent'])>.021
                    or plan['noises'][c]['observed_sha256']!=v['annotation_sha256'] or not m['classifier_training_key']):
                raise ValueError(f'Native membership or test output mismatch at {f}')
            result.append(dict(condition=c,method=arm,budget=b,seed=0,mlp=m['classifier_accuracy_percent'],
                               one_nn=m['accuracy_1nn_percent'],membership_key=v['membership_key'],annotation_sha256=v['annotation_sha256']))
    return result
