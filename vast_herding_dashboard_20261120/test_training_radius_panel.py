"""Reconcile the displayed controls to the scored orders and exercise the UI."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from vast_herding_dashboard_20261120 import training_radius_panel as r
from vast_herding_dashboard_20261120.test_direction_panel import figure

def check():
    q=r.read_data()
    assert len(q)==980*len(r.RULES)
    ref=r.study.ROOT
    p,ci=r.verification(q)
    pool=r.small_pools()
    heads=r.head_data()
    replay,audit=r.replay(q)
    assert len(r.small_table(pool,'clean'))==len(r.head_table(heads,'clean'))==10
    assert len(r.small_table(pool,'cifar100n'))==len(r.head_table(heads,'cifar100n'))==8
    assert len(r.replay_table(audit,'now1','sym30'))==5
    assert len(p)==1372 and len(ci)==72
    keys=['bank','condition','geometry']
    for tag in [*r.SETS,'immediate_comparisons']:
        file='immediate_comparisons' if tag=='immediate_comparisons' else tag+'_summary'
        s=pd.read_csv(ref/f'{file}.csv')
        if tag=='immediate_comparisons':s['end_budget']=1400
        for (name,limit),table in s.groupby(['reference','end_budget']):
            if name=='all':continue
            data=q[q.budget.le(limit)&q.geometry.isin(table.geometry.unique())].copy()
            z=table.set_index(keys).sort_index()
            gain=(data.scalar-data[name]).round(6)
            obs=gain.groupby([data[k] for k in keys])
            avg=obs.mean().dropna()
            assert avg.index.equals(z.index)
            np.testing.assert_allclose(avg,z.mean_pp,atol=2e-6)
            np.testing.assert_array_equal(obs.apply(lambda v:v.gt(0).sum()).loc[z.index],z.wins)
            np.testing.assert_array_equal(obs.apply(lambda v:v.eq(0).sum()).loc[z.index],z.ties)
    clean=q.query('geometry=="now3" and budget<=1400 and condition=="clean"')
    assert clean.shape[0]==70 and (clean.scalar>clean.maxherding).all() and (clean.scalar>clean.uherding).all()
    gain=(clean.scalar-clean.matched3).round(6)
    assert gain.gt(0).groupby(clean.bank).sum().to_dict()=={'simclr':13,'byol':12,'imagenet50':13,'barlow':8,'moco':8}
    for b,c,n in [('imagenet50','sym50',5),('moco','cifar100n',4),('byol','clean',5)]:
        first,second=r.rows(q,b,c,'now3')
        assert len(first)==len(r.RULES) and len(second)==n and len(r.validation_table(p,ci,c))==2*n
    app=AppTest.from_file(str(HERE/'coverherding_ablation_tab.py'),default_timeout=90).run()
    app.segmented_control(key='cova_study').set_value('Shared votes + discount').run()
    app.segmented_control(key='dir_family').set_value('Radius and weight').run()
    assert not app.exception and len(app.dataframe)==2 and app.selectbox(key='dir_ball_rule').value=='now3'
    bank=lambda b:app.selectbox(key='dir_bank').select(r.study.NAMES[b]).run()
    bank('byol')
    parts=q.query('bank=="byol" and condition=="clean" and geometry=="now3"').sort_values('budget')
    figure(app,r.RULES['now3'],parts.scalar)
    print('First chart',len(app.dataframe),flush=True)
    app.segmented_control(key='cova_view').set_value('Accuracy vs. reference').run()
    app.selectbox(key='direction_ref_radius_rules').set_value('directed').run()
    figure(app,r.RULES['now3'],parts.scalar-parts.directed)
    for g in ('density1','density3','nowfine','nowvalid','average3','neighbors','volume','rbf','double'):
        app.selectbox(key='dir_ball_rule').set_value(g).run()
        assert not app.exception
        parts=q.query('bank=="byol" and condition=="clean" and geometry==@g').sort_values('budget')
        name=app.selectbox(key='direction_ref_radius_rules').value
        figure(app,r.RULES[g],parts.scalar-parts[name])
    bank('imagenet50')
    app.selectbox(key='dir_case').set_value('sym40').run()
    app.segmented_control(key='dir_family').set_value('Immediate checks').run()
    assert not app.exception
    t=p.query('bank=="imagenet50" and geometry=="now3" and condition=="sym40"').sort_values('budget')
    figure(app,r.RULES['now3'],t.scalar-t.fine_pc)
    figure(app,r.RULES['now3'],t.val_rule-t.fine_pc_val,1)
    app.selectbox(key='dir_which_check').set_value('Noise replay').run()
    noise=replay.query('bank=="imagenet50" and condition=="sym40"').pivot(index='budget',columns='method',values='expected')
    figure(app,r.RULES['now3'],noise.now3-noise.maxherding)
    assert len(app.dataframe)==2 and len(app.dataframe[1].value)==9
    app.selectbox(key='dir_which_check').set_value('Smaller training pools').run()
    part=pool.query('bank=="imagenet50" and condition=="sym40"').groupby('budget').mean(numeric_only=True)
    figure(app,r.RULES['now3'],part.now3-part.anchor_pc)
    app.selectbox(key='dir_which_check').set_value('Test and validation').run()
    bank('simclr')
    app.selectbox(key='dir_case').set_value('cifar100n').run()
    assert not app.exception and len(app.dataframe[0].value)==8
    app.selectbox(key='dir_which_check').set_value('MLP and 1NN').run()
    head=heads.query('bank=="simclr" and condition=="cifar100n"').pivot(index='budget',columns='method',values='cpu_mlp')
    figure(app,r.RULES['now3'],head.now3-head.pc)
    app.selectbox(key='dir_immediate').set_value('now1').run()
    assert not app.exception and len(app.dataframe[0].value)==8
    app.segmented_control(key='cova_view').set_value('Pseudocode').run()
    assert not app.exception and 'Three radii · immediate' in app.markdown[-1].value
    print('Matched 17 settings, 25 subsets, 200 draws, 300-epoch MLPs, intervals, validation and plotted scores.')

if __name__=='__main__':check()
