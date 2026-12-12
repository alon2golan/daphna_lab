"""Run new native fits for a passing screen using the same data and classifier."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import evaluate as study


def measure(arm, cases, budgets, file):
    bank = 'cifar'
    rows, features, test, truth, observations = study.data(bank)
    fit = study.native.build_fitter(bank,features,test,truth)
    raw = study.native.original_checks(bank)
    previous = pd.read_csv(file).to_dict('records') if file.is_file() else []
    existing = {(r['condition'],r['draw'],r['budget']) for r in previous}
    for (case,draw),(labels,pin) in observations.items():
        if case not in cases:
            continue
        order = study.order(bank,arm,case,draw)
        for b in budgets:
            if (case,draw,b) in existing:
                continue
            ids = order[:b]
            key = study.native.membership(rows[ids],labels[ids])
            replay = raw[(raw.condition==case)&(raw.draw==draw)&(raw.seed==0)&(raw.budget==b)&
                         (raw.metric=='mlp')&(raw.annotation_sha256==pin)&(raw.membership_key==key)]
            if not replay.empty:
                assert replay.accuracy.nunique() == 1
                accuracy = replay.accuracy.iloc[0]
            else:
                accuracy = fit(ids,labels[ids])
            previous.append(dict(bank=bank,method=arm,condition=case,draw=draw,budget=b,seed=0,metric='mlp',
                annotation_sha256=pin,membership_key=key,test_count=len(truth),accuracy=accuracy))
            study.write(pd.DataFrame(previous),file)
            print(arm,case,b,round(accuracy,2),flush=True)


def main():
    cli=argparse.ArgumentParser()
    cli.add_argument('scope',choices=['check','full'])
    cli.add_argument('method',choices=['shared_pc','independent_pc',*study.CORE])
    args=cli.parse_args()
    folder=Path(__file__).resolve().parent/'confirmation_cifar'
    folder.mkdir(exist_ok=True)
    if args.scope=='check':
        assert args.method=='independent_pc'
        measure(args.method,['clean','cifar100n'],study.native.CENTER,folder/'independence_screen.csv')
    else:
        check=pd.read_csv(folder/'independence_screen.csv')
        pairs=pd.read_csv(study.ROOT/'paired.csv')
        screen=pairs.query('bank == "cifar" and condition == "clean" and candidate == "shared_pc" and reference == "best_three" and metric == "mlp"')
        matched=screen.merge(check[check.condition.eq('clean')],on=['budget','seed','draw','condition','annotation_sha256'],validate='one_to_one')
        assert len(screen)==len(matched)==4 and screen.delta_pp.gt(0).sum()>=3 and screen.delta_pp.mean()>=.5
        assert (matched.candidate_accuracy-matched.accuracy).mean()>0
        measure(args.method,['clean','cifar100n'],range(100,1401,100),folder/(args.method+'.csv'))


if __name__=='__main__':
    main()
