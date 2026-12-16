"""Cross-check support scores and chart arrays with frozen research reports."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from vast_herding_dashboard_20261120 import mass_panel as p, scarce_panel as sc
from vast_herding_dashboard_20261120.test_direction_panel import figure


def gains(frame,report):
    for (method,ref),t in report.groupby(['method','reference']):
        keys=['bank','condition']
        if 'half' in t:keys.extend(['half','metric'])
        if 'pool_seed' in t:keys.append('pool_seed')
        limits=t.limit.unique() if 'limit' in t else [1400]
        for limit in limits:
            q=frame[frame.budget.le(limit)]
            d=(q[method]-q[ref]).round(6)
            groups=pd.DataFrame({'wins':d.gt(0),'ties':d.eq(0),'mean_pp':d,'n':d.notna()})
            result=groups.groupby([q[k] for k in keys]).agg({'wins':'sum','ties':'sum','n':'sum','mean_pp':'mean'})
            expected=(t[t.limit.eq(limit)] if 'limit' in t else t).set_index(keys)
            np.testing.assert_allclose(result.loc[expected.index],expected[result.columns],atol=1.e-6,
                                       err_msg=f'{method} vs {ref} at {limit}')


def check():
    q,h=p.data()
    for stage in p.ARMS:
        gains(q,p.read(stage+'_summary'))
        gains(h,p.read(stage+'_mlp_summary'))
    gains(q,p.read('means_summary'))
    gains(q,p.read('means_delta'))
    for file in ['redundancy_summary','redundancy_delta']:
        gains(q,pd.read_csv(p.ev.ROOT/(file+'.csv')))
    subsets=p.subset_data()
    gains(subsets,p.read('subsets_summary'))
    gains(subsets[subsets.bank.isin(p.ev.FOCUS)],pd.read_csv(p.ev.ROOT/'view_pools_summary.csv'))
    half=p.halves()
    gains(half,p.read('half_summary'))
    direct=p.transfers()
    for k,t in p.read('direct_summary').groupby('kernel'):
        gains(direct[k],t)
    x,y=sc.paired()
    for frame,field in [(x,'one_nn'),(y,'cpu_mlp')]:
        report=pd.read_csv(p.ev.ROOT/f'resolved_{field}_summary.csv')
        gains(frame,report[report.reference.isin(frame.columns)])
    app=AppTest.from_file(str(HERE/'coverherding_ablation_tab.py'),default_timeout=60).run()
    app.segmented_control(key='cova_study').set_value('Support normalization').run()
    assert not app.exception and len(app.dataframe)==2,app.exception
    for i,frame in enumerate([h,q]):
        g=frame[frame.bank.eq('byol')&frame.condition.eq('clean')].sort_values('budget')
        for m in ['dimension','source','now3','unit']:
            figure(app,p.NAMES[m],g[m],i)
    app.segmented_control(key='cova_view').set_value('Accuracy vs. reference').run()
    for bank,c in [('byol','clean'),('simclr','cifar100n'),('imagenet50','clean'),('barlow','sym40')]:
        app.selectbox(key='mass_bank').set_value(bank).run()
        app.selectbox(key='mass_case').set_value(c).run()
        for m in ['now3','originals']:
            app.selectbox(key='direction_ref_mass').set_value(m).run()
            assert not app.exception,app.exception
            for i,frame in enumerate([q,h]):
                g=frame[frame.bank.eq(bank)&frame.condition.eq(c)].sort_values('budget')
                if len(g):figure(app,p.NAMES['dimension'],g.dimension-g[m],-1-i)
    app.selectbox(key='mass_mode').set_value('Equal source').run()
    figure(app,p.NAMES['balanced'],gains_for(q,'barlow','sym40','balanced','originals'))
    app.selectbox(key='mass_mode').set_value('Fixed means').run()
    app.selectbox(key='direction_ref_mass').set_value('dimension').run()
    for m in p.MEANS:
        figure(app,p.NAMES[m],gains_for(q,'barlow','sym40',m,'dimension'))
    app.selectbox(key='mass_mode').set_value('Repeated support').run()
    for b,c in [('barlow','sym40'),('imagenet50','clean'),('byol','cifar100n')]:
        app.selectbox(key='mass_bank').set_value(b).run()
        app.selectbox(key='mass_case').set_value(c).run()
        app.selectbox(key='direction_ref_mass').set_value('now3').run()
        assert not app.exception
        for m in p.REPEATS:
            figure(app,p.NAMES[m],gains_for(q,b,c,m,'now3'))
    app.radio(key='mass_pool').set_value('80% subsets').run()
    assert not app.exception and len(app.dataframe[0].value)==29
    assert app.dataframe[0].value['Weight'].eq('Graph prediction').sum()==3
    mean=subsets.groupby(p.KEY,as_index=False).mean(numeric_only=True)
    figure(app,p.NAMES['dimension'],gains_for(mean,'byol','clean','dimension','balls'))
    figure(app,p.NAMES['both_scale'],gains_for(mean,'byol','clean','both_scale','balls'))
    app.selectbox(key='mass_sub_case').set_value('cifar100n').run()
    app.selectbox(key='mass_sub_seed').set_value(104).run()
    app.selectbox(key='direction_ref_mass_sub').set_value('unit3').run()
    for m in [*p.MEANS,'instantf','both_scale','visual_prediction']:
        figure(app,p.NAMES[m],gains_for(subsets[subsets.pool_seed.eq(104)],'byol','cifar100n',m,'unit3'))
    app.radio(key='mass_pool').set_value('Disjoint halves').run()
    app.selectbox(key='mass_half_idx').set_value(1).run()
    app.selectbox(key='direction_ref_mass_half').set_value('sweep').run()
    sub=half[half.half.eq(1)&half.metric.eq('one_nn')]
    figure(app,p.NAMES['dimension'],gains_for(sub,'byol','clean','dimension','sweep'))
    app.radio(key='mass_pool').set_value('Direct transfers').run()
    app.selectbox(key='mass_direct_bank').set_value('imagenet50').run()
    app.selectbox(key='mass_direct_case').set_value('asym30').run()
    for k,m in p.PARENTS.items():
        app.selectbox(key='mass_direct_kernel').set_value(k).run()
        app.selectbox(key='direction_ref_mass_direct').set_value(m).run()
        figure(app,p.NAMES['dimension'],gains_for(direct[k],'imagenet50','asym30','dimension','unit'))
    app.segmented_control(key='cova_study').set_value('Uncertainty weights').run()
    app.radio(key='scarce_group').set_value('Confidence discount').run()
    app.selectbox(key='direction_ref_scarce').set_value('calibrated').run()
    for i,frame in enumerate([y,x]):
        for m in sc.RESOLVED:
            figure(app,sc.NAMES[m],gains_for(frame,'byol','clean',m,'calibrated'),i)
    app.segmented_control(key='cova_study').set_value('Support normalization').run()
    app.segmented_control(key='cova_view').set_value('Pseudocode').run()
    assert not app.exception and '### Support normalization' in app.markdown[-1].value
    print('Validated paired scores, confidence discount, direct transfers, halves, curves and pseudocode')


def gains_for(frame,b,c,m,r):
    g=frame[frame.bank.eq(b)&frame.condition.eq(c)].sort_values('budget')
    return g[m]-g[r]


if __name__=='__main__':
    check()
