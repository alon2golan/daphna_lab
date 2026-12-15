"""Validate all paired budget rows and plotted values on the isolated ablation route."""
from pathlib import Path
import sys
import json
import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from vast_herding_dashboard_20261120 import balance_panel as ui
from vast_herding_dashboard_20261120.test_covherding_nine import numbers

def compare(f,methods,file):
    saved=pd.read_csv(ui.study.ROOT/(file+'_scores.csv'))
    if 'metric' in saved:saved=saved[saved.metric.eq('one_nn')]
    scores=saved.set_index(['method','reference','bank','condition']).sort_index()
    part=f[f.budget.le(1400)]
    for m in methods:
        for r in sorted(set(saved.reference)-{'disagreement'}):
            target=scores.loc[m,r]
            diff=(part[m]-part[r]).round(6)
            group=diff.groupby([part.bank,part.condition])
            np.testing.assert_allclose(group.mean(),target.mean_pp,atol=1e-6)
            np.testing.assert_array_equal(group.apply(lambda d:d.gt(0).sum()),target.wins)
            np.testing.assert_array_equal(group.apply(lambda d:d.eq(0).sum()),target.ties)

def figure(app,label,expected,index=0):
    assert not app.exception
    fig=json.loads(app.get('plotly_chart')[index].proto.spec)['data']
    trace=next(e for e in fig if e['legendgroup']==label)
    np.testing.assert_allclose(numbers(trace['y']),expected,atol=1e-5)

def check():
    f,raw=ui.read()
    assert len(raw)==8820 and len(f)==980
    compare(f,ui.MASS,'support_mass')
    compare(f,ui.MISSING,'represented')
    net=ui.cpu_data(raw)
    assert len(net)==378 and len(ui.diagnostic(net))==6
    stats=ui.cpu_summary(net)
    assert len(stats)==12 and stats.iloc[5]['MLP vs. best of three']=='17/30 (+0.24)'
    app=AppTest.from_file(str(HERE/'coverherding_ablation_tab.py'),default_timeout=50).run()
    app.segmented_control(key='cova_study').set_value('Vote balance').run()
    assert not app.exception and len(app.dataframe)==3
    assert app.selectbox(key='balance_case').value=='clean'
    app.segmented_control(key='cova_view').set_value('Accuracy vs. reference').run()
    for name,kwargs,methods,file,m,r in [
        ('Target weights',{},ui.WEIGHTS,None,'mass_disagreement','fine_pc'),
        ('Class votes',{'graph':True},ui.GRAPH,'graph_vote','graph_unit','fine_pc'),
        ('Peer advantage',{'peer':True},ui.PEER,'advantage','warm_typical','fine_pc'),
        ('MaxHerding rank',{'rank':True},ui.RANK,'beat_random','mh_hit_rank','maxherding')]:
        t,d=ui.read(**kwargs)
        if file:compare(t,methods,file)
        app.segmented_control(key='balance_family').set_value(name).run()
        app.selectbox(key='balance_bank').select(ui.study.NAMES['imagenet50']).run()
        app.selectbox(key='balance_case').set_value('sym40').run()
        q=t[t.bank.eq('imagenet50')&t.condition.eq('sym40')].sort_values('budget')
        figure(app,methods[m],q[m]-q[r])
        app.selectbox(key='balance_bank').select(ui.study.NAMES['byol']).run()
        app.selectbox(key='balance_case').set_value('cifar100n').run()
        assert not app.exception and len(app.dataframe)==3
        assert len(app.dataframe[1].value)==(11 if kwargs.get('peer') or kwargs.get('rank') else 19)
    app.segmented_control(key='balance_family').set_value('MLP check').run()
    app.selectbox(key='balance_case').set_value('sym20').run()
    assert len(app.dataframe)==2
    subset=net[net.bank.eq('byol')&net.condition.eq('sym20')]
    for i,k in enumerate(['cpu_mlp','one_nn']):
        w=subset.pivot(index='budget',columns='method',values=k)
        figure(app,ui.MLP['missing_class'],w.missing_class-w.fine_pc,i)
    app.segmented_control(key='cova_view').set_value('Pseudocode').run()
    assert not app.exception and 'Missing class' in app.markdown[-1].value
    print('Verified vote weights, class votes, peer advantage, MaxHerding rank, CPU and paired reference curves.')

if __name__=='__main__':check()
