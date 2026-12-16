"""Compare every gain to the research tables and representative charts to raw scores."""
import sys
from pathlib import Path
from streamlit.testing.v1 import AppTest

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from vast_herding_dashboard_20261120 import chance_weight_panel as p
from vast_herding_dashboard_20261120.test_mass_panel import gains
from vast_herding_dashboard_20261120.test_direction_panel import figure


def check():
    q,h,g=p.data()
    gains(q,p.READ('two_chances_summary'))
    gains(h,p.READ('two_chances_mlp_summary').query("metric=='cpu_mlp'"))
    gains(g,p.READ('ball_share_summary'))
    s,u=p.margin_data()
    gains(s,p.READ('margin_shape_summary'))
    gains(u,p.READ('margin_shape_mlp_summary'))
    mass=p.prior.mass
    v,heads=mass.view_data(*mass.data(),split=True)
    for report in ['view_split_summary','view_split_delta','view_split_controls']:
        gains(v,p.READ(report))
    for report in ['view_split_mlp_summary','view_split_mlp_delta']:
        gains(heads,p.READ(report))
    sub=mass.subset_data()
    gains(sub[sub.bank.isin(mass.ev.FOCUS)],p.READ('view_split_pool_summary'))
    for c in ['clean','cifar100n']:
        assert len(mass.view_intervals(v,c,split=True))==(6 if c=='clean' else 4)
    assert len(s)==100 and len(u)==70 and set(u)&set(p.MARGINS)=={'either_test'}
    app=AppTest.from_file(str(HERE/'coverherding_ablation_tab.py'),default_timeout=90).run()
    app.segmented_control(key='cova_study').set_value('Support normalization').run()
    app.radio(key='mass_pool').set_value('Replacement chances').run()
    assert not app.exception,app.exception
    assert len(app.dataframe)==1 and len(app.dataframe[0].value)==10
    first=app.dataframe[0].value.iloc[0]
    assert first['Method']=='Two chances'
    app.segmented_control(key='cova_view').set_value('Accuracy vs. reference').run()
    for k,b,c,r,frames in [
            ('pc','byol','sym20','available',[h,q]),
            ('pc','barlow','asym40','fine_pc',[q]),
            ('mix','imagenet50','sym50','originals',[h,q]),
            ('mix','simclr','cifar100n','mix_available',[h,q]),
            ('mh','byol','sym40','relative_votes',[g]),
            ('mh','imagenet50','clean','maxherding',[g]),
            ('margin','byol','clean','consensus',[u,s]),
            ('margin','imagenet50','clean','originals',[u,s]),
            ('margin','simclr','cifar100n','both_tests',[s])]:
        for key,val in [('chance_kernel',k),('chance_bank',b),('chance_case',c),('direction_ref_chances_'+k,r)]:
            if app.selectbox(key=key).value!=val:app.selectbox(key=key).set_value(val).run()
            assert not app.exception,app.exception
        assert len(app.get('plotly_chart'))==len(frames)
        for i,t in enumerate(frames):
            z=t[t.bank.eq(b)&t.condition.eq(c)].sort_values('budget')
            for m in p.controls(k)[0]:
                if m in z:figure(app,p.NAMES[m],z[m]-z[r],i)
    app.radio(key='mass_pool').set_value('Original pools').run()
    app.selectbox(key='mass_mode').set_value('Feature split').run()
    app.selectbox(key='direction_ref_mass').set_value('instantf').run()
    assert not app.exception,app.exception
    bank=app.selectbox(key='mass_bank').value
    z=v[v.bank.eq(bank)&v.condition.eq('clean')].sort_values('budget')
    for m in mass.SPLIT:
        figure(app,mass.NAMES[m],z[m]-z.instantf,-1)
    app.segmented_control(key='cova_view').set_value('Pseudocode').run()
    assert not app.exception,app.exception
    assert any('#### Replacement chances' in md.value for md in app.markdown)
    assert any('#### Feature split' in md.value for md in app.markdown)
    for link in ['graph-prediction','replacement-chances']:
        deep=AppTest.from_file(str(HERE/'coverherding_ablation_tab.py'),default_timeout=90)
        deep.query_params['study']=link
        deep.run()
        assert not deep.exception,deep.exception
        assert deep.segmented_control(key='cova_view').value=='Accuracy vs. reference'
        if link=='graph-prediction':
            assert deep.selectbox(key='mass_mode').value=='Feature split'
            assert deep.selectbox(key='direction_ref_mass').value=='originals'
            for i,f in enumerate([heads,v]):
                d=f[f.bank.eq('byol')&f.condition.eq('clean')].sort_values('budget')
                figure(deep,mass.NAMES['visual_prediction'],d.visual_prediction-d.originals,i)
            deep.radio(key='mass_pool').set_value('80% subsets').run()
            deep.selectbox(key='direction_ref_mass_sub').set_value('instantf').run()
            submean=sub[sub.bank.eq('byol')&sub.condition.eq('clean')].groupby('budget').mean(numeric_only=True)
            figure(deep,mass.NAMES['visual_prediction'],submean.visual_prediction-submean.instantf)
        else:
            assert deep.radio(key='mass_pool').value=='Replacement chances'
    print('Verified replacement, Gaussian and margin curves, first batches, scores and formulas')


if __name__=='__main__':check()
