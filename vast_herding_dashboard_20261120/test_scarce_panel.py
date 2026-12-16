"""Verify each matched gain against the research output, including plotted traces."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from vast_herding_dashboard_20261120 import scarce_panel as p
from vast_herding_dashboard_20261120.test_direction_panel import figure


def check():
    q,h=p.paired()
    nos,net=p.noise_data()
    for field,g in [('one_nn',nos),('cpu_mlp',net)]:
        t=pd.concat([pd.read_csv(p.ev.ROOT/f'noisy_{study}_{field}_summary.csv')
                     for study in ['share','pair','endpoint','temporal','class_rank']])
        for row in t.itertuples():
            frame=g[g.bank.eq(row.bank)&g.condition.eq(row.condition)]
            d=(frame[row.method]-frame[row.reference]).round(6)
            assert len(d)==row.n and d.gt(0).sum()==row.wins and d.eq(0).sum()==row.ties
            assert abs(d.mean()-row.mean_pp)<1e-6
    for study in p.GROUPS:
        for metric,frame in [('one_nn',q),('cpu_mlp',h)]:
            summary=pd.read_csv(p.ev.ROOT/f'{study}_{metric}_summary.csv')
            for row in summary.itertuples():
                if row.reference not in frame:continue
                g=frame[frame.bank.eq(row.bank)&frame.condition.eq(row.condition)&frame.budget.le(row.limit)]
                d=(g[row.method]-g[row.reference]).round(6)
                assert len(d)==row.n and d.notna().all()
                assert d.gt(0).sum()==row.wins and d.eq(0).sum()==row.ties,(row,d)
                assert abs(d.mean()-row.mean_pp)<1e-6
    assert len(p.score(q,h,'clean'))==24 and len(p.score(q,h,'cifar100n'))==16
    assert p.joint(q,h,'clean').Pairs.eq(42).all()
    assert p.joint(q,h,'cifar100n').Pairs.eq(28).all()
    app=AppTest.from_file(str(HERE/'coverherding_ablation_tab.py'),default_timeout=60).run()
    app.segmented_control(key='cova_study').set_value('Uncertainty weights').run()
    assert not app.exception and len(app.dataframe)==2
    for i,frame in enumerate([h,q]):
        g=frame[frame.bank.eq('byol')&frame.condition.eq('clean')].sort_values('budget')
        for m in [*p.ARMS,'calibrated','published','poisson']:
            figure(app,p.NAMES[m],g[m],i)
    app.segmented_control(key='cova_view').set_value('Accuracy vs. reference').run()
    for b,c in [('byol','clean'),('byol','cifar100n'),('simclr','clean'),('simclr','cifar100n'),('imagenet50','clean')]:
        app.selectbox(key='scarce_bank').set_value(b).run()
        app.selectbox(key='scarce_case').set_value(c).run()
        assert not app.exception,app.exception
        for r in ['calibrated','originals','published']:
            app.selectbox(key='direction_ref_scarce').set_value(r).run()
            assert not app.exception and len(app.get('plotly_chart'))==2
            for i,frame in enumerate([h,q]):
                g=frame[frame.bank.eq(b)&frame.condition.eq(c)&frame[r].notna()].sort_values('budget')
                for m in p.ARMS:
                    figure(app,p.NAMES[m],g[m]-g[r],i)
    for b in p.ev.FOCUS:
        app.selectbox(key='scarce_bank').set_value(b).run()
        for c in ['sym20','sym50']:
            app.selectbox(key='scarce_case').set_value(c).run()
            app.selectbox(key='direction_ref_scarce_noise').set_value('originals').run()
            assert not app.exception and len(app.get('plotly_chart'))==2
            assert [len(table.value) for table in app.dataframe]==[12,72]
            screen=app.dataframe[0].value
            row=screen[screen.Classifier.eq('MLP')&screen.Weight.eq('Class pair')].iloc[0]
            assert row['vs. MaxHerding']=='18/18 (+2.35)' and row['vs. Best U-Herding']=='14/18 (+1.24)'
            assert row['vs. Best ProbCover']=='14/18 (+0.50)' and row['vs. Best of three']=='10/18 (+0.14)'
            for i,frame in enumerate([net,nos]):
                g=frame[frame.bank.eq(b)&frame.condition.eq(c)].sort_values('budget')
                for m in p.NOISY:
                    figure(app,p.NAMES[m],g[m]-g.originals,i)
                figure(app,'U-Herding · released replay',g.published-g.originals,i)
                if b=='imagenet50' and c=='sym50' and i==1:
                    figure(app,'U-Herding · original archive',g.archive-g.originals,i)
    app.segmented_control(key='cova_view').set_value('Pseudocode').run()
    assert not app.exception and '### Uncertainty weights' in app.markdown[-1].value
    print('Paired gains, 1NN and MLP traces, all banks and uncertainty pseudocode passed')


if __name__=='__main__':
    check()
