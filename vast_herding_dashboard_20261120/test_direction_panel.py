"""Verify all selection pairs, scorecards, common heads and live chart numbers."""
from pathlib import Path
import sys
import json
import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from vast_herding_dashboard_20261120 import direction_panel as ui
from vast_herding_dashboard_20261120.test_covherding_nine import numbers

def figure(app,label,expected,index=0):
    assert not app.exception
    traces=json.loads(app.get('plotly_chart')[index].proto.spec)['data']
    line=next(t for t in traces if t['legendgroup']==label)
    np.testing.assert_allclose(numbers(line['y']),expected,atol=1e-5)

def check():
    refs=ui.study.ROOT
    for mode,tag in [('anchor','direction_anchor'),('fine','direction'),('valid','direction_valid')]:
        q,raw=ui.data(mode)
        assert len(q)==980
        if mode=='valid':continue
        saved=pd.read_csv(refs/(tag+'_scores.csv'))
        z=q[q.budget.le(1400)]
        for (m,r),p in saved.groupby(['method','reference']):
            gains=(z[m]-z[r]).round(6)
            d=gains.groupby([z.bank,z.condition])
            s=p.set_index(['bank','condition']).sort_index()
            assert len(s)==49
            np.testing.assert_allclose(d.mean(),s.mean_pp,atol=1e-6)
            np.testing.assert_array_equal(d.apply(lambda a:a.gt(0).sum()),s.wins)
            np.testing.assert_array_equal(d.apply(lambda a:a.eq(0).sum()),s.ties)
    pools=ui.pools()
    agg=pd.read_csv(refs/'direction_pool_scores.csv')
    for key,p in pools.groupby(['bank','condition']):
        a=agg[agg.bank.eq(key[0])&agg.condition.eq(key[1])]
        for row in a.itertuples():
            d=(p[ui.PRIMARY]-p[row.reference]).round(6)
            assert d.groupby(p.budget).mean().round(6).gt(0).sum()==row.wins
            assert d.groupby(p.pool_seed).mean().gt(0).sum()==row.positive
            np.testing.assert_allclose(d.mean(),row.mean_pp,atol=1e-6)
    q,raw=ui.data('anchor')
    clean=q[q.condition.eq('clean')&q.budget.le(1400)]
    w=(clean[ui.PRIMARY]-clean.best3).round(6)
    assert w.gt(0).groupby(clean.bank).sum().to_dict()=={'byol':11,'simclr':14,'barlow':14,'moco':6,'imagenet50':12}
    assert len(ui.intervals(q,'clean',ui.PRIMARY))==15 and len(ui.intervals(q,'cifar100n',ui.PRIMARY))==12
    assert len(ui.paper_data())==406 and len(ui.parts_data())==980
    cpu=ui.cpu()
    assert len(cpu)==1134 and len(ui.cpu_table(cpu,'clean',ui.PRIMARY))==5
    app=AppTest.from_file(str(HERE/'coverherding_ablation_tab.py'),default_timeout=40).run()
    app.segmented_control(key='cova_study').set_value('Shared votes + discount').run()
    assert not app.exception and app.selectbox(key='dir_case').value=='clean'
    app.segmented_control(key='cova_view').set_value('Accuracy vs. reference').run()
    for family,mode in ui.EXPERIMENTS.items():
        app.segmented_control(key='dir_family').set_value(family).run()
        assert not app.exception
        app.selectbox(key='dir_bank').select(ui.study.NAMES['imagenet50']).run()
        assert not app.exception
        if mode in ui.RADIUS:
            frame,_=ui.data(mode)
            d=frame[frame.bank.eq('imagenet50')&frame.condition.eq('clean')].sort_values('budget')
            figure(app,ui.BASIS[ui.PRIMARY],d[ui.PRIMARY]-d.pc)
        if mode=='parts':
            app.selectbox(key='dir_parent').set_value('split').run()
            table=ui.parts_data()
            d=table[table.bank.eq('imagenet50')&table.condition.eq('clean')].sort_values('budget')
            figure(app,ui.LOCAL['local_average'],d.local_average-d.split)
        if mode=='papers':
            d=ui.paper_data().query('bank=="imagenet50" and condition=="clean"').sort_values('budget')
            figure(app,'TypiClust',d.typiclust-d.pc)
        if mode=='pools':
            d=pools.query('bank=="imagenet50" and condition=="clean"').groupby('budget')[[ui.PRIMARY,'anchor_pc']].mean()
            figure(app,ui.BASIS[ui.PRIMARY],d[ui.PRIMARY]-d.anchor_pc)
        if mode=='mlp':
            d=cpu.query('bank=="imagenet50" and condition=="clean"')
            for j,h in enumerate(['cpu_mlp','one_nn']):
                w=d.pivot(index='budget',columns='method',values=h)
                figure(app,ui.BASIS[ui.PRIMARY],w[ui.PRIMARY]-w.pc,j)
        app.selectbox(key='dir_bank').select(ui.study.NAMES['simclr']).run()
        app.selectbox(key='dir_case').set_value('cifar100n').run()
        assert not app.exception
        if mode!='mlp':
            app.selectbox(key='dir_case').set_value('sym40').run()
            assert not app.exception
        app.selectbox(key='dir_case').set_value('clean').run()
    app.segmented_control(key='cova_view').set_value('Pseudocode').run()
    assert not app.exception and 'Share credit inside each ball' in app.markdown[-1].value
    print('All seven shared-vote views, radius controls, 25 pools, 54 intervals, and MLP/1NN histories passed.')

if __name__=='__main__':check()
