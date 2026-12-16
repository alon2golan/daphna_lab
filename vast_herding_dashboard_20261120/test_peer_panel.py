"""Check paired gains, scorecard cells and points actually plotted by Streamlit."""
import sys
from pathlib import Path
import pandas as pd
from streamlit.testing.v1 import AppTest

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from vast_herding_dashboard_20261120 import peer_panel as p
from vast_herding_dashboard_20261120.test_mass_panel import gains
from vast_herding_dashboard_20261120.test_direction_panel import figure


def check():
    data,h=p.paired()
    q=data['mix']
    for report in ['peer_diversity_summary','peer_diversity_delta','route_weight_summary',
                   'route_weight_delta','path_control_summary','available_summary','available_mix_summary']:
        gains(q,p.read(report))
    for report in ['peer_direct_summary','route_direct_summary']:
        for k,t in p.read(report).groupby('kernel'):
            gains(data[k],t)
    for metric,t in p.read('peer_comparison').groupby('metric'):
        gains(q if metric=='1NN' else h,t)
    gains(h,p.read('peer_diversity_mlp_summary'))
    noisy=p.noisy_heads(q)
    gains(noisy,p.read('available_mlp_summary').query("metric=='cpu_mlp'"))
    app=AppTest.from_file(str(HERE/'coverherding_ablation_tab.py'),default_timeout=90).run()
    app.segmented_control(key='cova_study').set_value('Support normalization').run()
    app.radio(key='mass_pool').set_value('Target priors').run()
    assert not app.exception,app.exception
    assert len(app.dataframe)==3
    assert app.dataframe[0].value.shape[0]==3 and app.dataframe[1].value.shape[0]==20
    first=app.dataframe[1].value.iloc[0]
    assert first['Weight']=='More agreement'
    app.segmented_control(key='cova_view').set_value('Accuracy vs. reference').run()
    for k,b,c,r in [('mix','byol','clean','instantf'),('mix','simclr','cifar100n','originals'),
                    ('pc','simclr','asym50','fine_pc'),('pc100','byol','clean','originals'),
                    ('mh','imagenet50','clean','maxherding'),('closer','imagenet50','sym40','disagreement'),('closer','imagenet50','sym50','originals'),
                    ('closer','moco','sym20','mix_disagreement'),('closer','barlow','cifar100n','originals')]:
        for key,val in [('peer_kernel',k),('peer_bank',b),('peer_case',c),('direction_ref_peer_'+k,r)]:
            if app.selectbox(key=key).value!=val:app.selectbox(key=key).set_value(val).run()
            assert not app.exception,app.exception
        frames=[h,data[k]] if k=='mix' else [data[k]]
        if k=='closer' and b=='imagenet50':
            assert len(app.dataframe[-1].value)==48
            if c=='sym50':
                frames.insert(0,noisy)
                assert list(app.dataframe[-2].value.index)==['Mix start · disagreement','Mix start · available','Change (pp)']
        assert len(app.get('plotly_chart'))==len(frames)
        for i,t in enumerate(frames):
            g=t[t.bank.eq(b)&t.condition.eq(c)].sort_values('budget')
            for m in (p.NOISE if k=='closer' else ['agree_pair'] if t is h else p.ARMS):
                if m in g:figure(app,p.NAMES[m],g[m]-g[r],i)
    app.segmented_control(key='cova_view').set_value('Pseudocode').run()
    assert not app.exception,app.exception
    assert any('#### Target priors' in md.value for md in app.markdown)
    print('Verified target priors, matched starts, 1NN and MLP scorecards and curves')


if __name__=='__main__':check()
