"""All 8,600 acquisition scores and 210 MLP checks and paired gains, default conditions and plotted differences."""
from pathlib import Path
import sys
import json
import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from vast_herding_dashboard_20261120 import noise_panel as ui
from vast_herding_dashboard_20261120.test_covherding_nine import numbers


def check():
    f,raw=ui.read()
    saved=pd.read_csv(ui.study.ROOT/'noise_scores.csv')
    assert len(saved)==49*7*8
    assert len(raw)==6860
    t=f[f.budget.le(1400)]
    for m in ui.ARMS:
        assert len(ui.breakdown(f,m))==19
        for r in saved.reference.unique():
            stats=saved[saved.method.eq(m)&saved.reference.eq(r)].set_index(['bank','condition']).sort_index()
            gain=(t[m]-t[r]).round(6).groupby([t.bank,t.condition])
            np.testing.assert_allclose(stats.mean_pp,gain.mean(),atol=1e-6)
            np.testing.assert_array_equal(stats.wins,gain.apply(lambda v:v.gt(0).sum()))
            np.testing.assert_array_equal(stats.ties,gain.apply(lambda v:v.eq(0).sum()))
    app=AppTest.from_file(str(HERE/'coverherding_ablation_tab.py'),default_timeout=50).run()
    app.segmented_control(key='cova_study').set_value('Closer votes').run()
    assert not app.exception and len(app.dataframe)==3
    app.segmented_control(key='cova_view').set_value('Accuracy vs. reference').run()
    for b,label in ui.study.NAMES.items():
        app.selectbox(key='noisec_bank').select(label).run()
        app.selectbox(key='noisec_case').set_value('sym40').run()
        assert not app.exception
        fig=json.loads(app.get('plotly_chart')[0].proto.spec)['data']
        q=f[f.bank.eq(b)&f.condition.eq('sym40')].sort_values('budget')
        assert len(fig)==7 and len(q)==20
        trace=next(e for e in fig if e['legendgroup']==ui.ARMS['smooth'])
        np.testing.assert_allclose(numbers(trace['y']),q.smooth-q.fine_pc,atol=1e-5)
    app.selectbox(key='noisec_bank').select(ui.study.NAMES['imagenet50']).run()
    app.selectbox(key='noisec_case').set_value('asym50').run()
    assert not app.exception
    app.selectbox(key='noisec_bank').select(ui.study.NAMES['byol']).run()
    app.selectbox(key='noisec_case').set_value('cifar100n').run()
    assert not app.exception
    q,gauss=ui.read(True)
    audit=pd.read_csv(ui.study.ROOT/'relative_scores.csv')
    assert len(gauss)==1740 and len(audit)==3*9*29
    sub=q[q.budget.le(1400)]
    for m in ui.GAUSSIAN:
        assert len(ui.breakdown(q,m))==11
        for r in set(audit.reference).difference({'disagreement'}):
            target=audit[audit.method.eq(m)&audit.reference.eq(r)].set_index(['bank','condition']).sort_index()
            d=(sub[m]-sub[r]).round(6).groupby([sub.bank,sub.condition])
            np.testing.assert_allclose(d.mean(),target.mean_pp,atol=1e-6)
            np.testing.assert_array_equal(d.apply(lambda a:a.gt(0).sum()),target.wins)
    app.segmented_control(key='noisec_family').set_value('MaxHerding').run()
    for bank in ui.MAIN:
        app.selectbox(key='noisec_bank').select(ui.study.NAMES[bank]).run()
        app.selectbox(key='noisec_case').set_value('sym20').run()
        assert not app.exception
        data=q[q.condition.eq('sym20')&q.bank.eq(bank)].sort_values('budget')
        fig=json.loads(app.get('plotly_chart')[0].proto.spec)['data']
        trace=next(e for e in fig if e['legendgroup']==ui.GAUSSIAN['relative_votes'])
        np.testing.assert_allclose(numbers(trace['y']),data.relative_votes-data.maxherding,atol=1e-5)
    app.segmented_control(key='noisec_family').set_value('MLP check').run()
    cpu=ui.cpu_data()
    assert len(ui.cpu_card(cpu))==12
    for bank,label in ui.study.NAMES.items():
        app.selectbox(key='noisec_bank').select(label).run()
        app.selectbox(key='noisec_case').set_value('sym50').run()
        assert not app.exception and len(app.get('plotly_chart'))==2
        for j,field in enumerate(['cpu_mlp','one_nn']):
            part=cpu[cpu.bank.eq(bank)&cpu.condition.eq('sym50')].pivot(index='budget',columns='method',values=field)
            fig=json.loads(app.get('plotly_chart')[j].proto.spec)['data']
            trace=next(e for e in fig if e['legendgroup']==ui.ARMS['smooth'])
            np.testing.assert_allclose(numbers(trace['y']),part.smooth-part.fine_pc,atol=1e-5)
    app.segmented_control(key='noisec_family').set_value('Fresh draws').run()
    assert not app.exception and len(app.dataframe)==2
    fresh=ui.repeat_data()
    assert len(ui.repeat_summary(fresh,ui.FRESH))==56
    saved=pd.read_csv(ui.study.ROOT/'gap_repeat_scores.csv')
    for b in ui.MAIN:
        app.selectbox(key='repeat_cova_bank').select(ui.study.NAMES[b]).run()
        assert not app.exception
        f=fresh[fresh.bank.eq(b)&fresh.condition.eq('sym20')]
        avg=f.groupby('budget')[['smooth','maxherding']].mean()
        fig=json.loads(app.get('plotly_chart')[0].proto.spec)['data']
        trace=next(e for e in fig if e['legendgroup']==ui.ARMS['smooth'])
        np.testing.assert_allclose(numbers(trace['y']),avg.smooth-avg.maxherding,atol=1e-5)
    for (b,c),p in fresh[fresh.budget.le(1400)].groupby(['bank','condition']):
        for m in ui.FRESH:
            d=(p[m]-p.strongest).groupby(p.budget).mean().round(6)
            row=saved[saved.bank.eq(b)&saved.condition.eq(c)&saved.method.eq(m)&saved.reference.eq('strongest')]
            assert int(d.gt(0).sum())==row.wins.item()
            np.testing.assert_allclose(d.mean(),row.mean_pp.item(),atol=1e-6)
    print('Verified 8,600 acquisition scores, 210 CPU fits and three matched fresh draws against plotted differences.')

if __name__=='__main__':check()
