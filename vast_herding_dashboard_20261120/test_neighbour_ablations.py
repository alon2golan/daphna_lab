"""Check paired deltas, coverage, all controls and heatmaps against the packed results."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from vast_herding_dashboard_20261120 import neighbour_ablations as app

def check():
    with np.load(app.SOURCE) as f: data={k:f[k] for k in f.files}
    assert len(data['keys'])==310 and len(data['repeats'])==24
    assert len(set(app.label(k) for k in data['keys']))==310
    for mode in (0,1,2,3):
        for c in app.CASES:
            d=app.select(data,'all',c,'all',mode)
            assert set().union(*map(set,app.sets(d).values()))==set(d)
            assert d[app.REF].shape==({'sym':36,'human':6}.get(c,9),20)
            assert all(np.isfinite(v).all() and v.min()>=0 and v.max()<=100 for v in d.values())
    for b in ['byol','simclr','imagenet50']:
        for c in ['clean','sym20','sym30','sym40','sym50']+(['human'] if b!='imagenet50' else []):
            j=['clean','sym20','sym30','sym40','sym50','human'].index(c)
            for i,sel in enumerate(['random','max','pc']):
                selected=app.select(data,b,c,sel)
                v=data[b+'0'][data['keys'].tolist().index(app.REG),:,j,:,1]
                test=v[:10].mean(0) if not i else v[i+9]
                np.testing.assert_allclose(selected[app.REG][0],test*100./data[b+'_den'][1])
    for c in ('clean','sym','human'):
        d=app.select(data,'all',c,'all')
        ranks=app.ranking(d,app.REF,14)
        row=ranks[ranks.ID.eq(app.REG)].iloc[0]
        assert row['Pairs']=={'clean':126,'sym':504,'human':84}[c]
        assert row['Wins']=={'clean':117,'sym':492,'human':84}[c]
        steady=app.ranking(d,app.REF,20).set_index('ID').loc[app.STABLE]
        assert steady['Wins']=={'clean':179,'sym':719,'human':120}[c]
        assert steady['Losses']==0
        fig=app.curve(d,[app.REF,app.REG],app.REF)
        np.testing.assert_array_equal(fig.data[0].y,0)
        assert abs(np.mean(fig.data[1].y[:14])-row['Gain (pp)'])<1e-6
        for grid in ['Neighbour count','Local shrinkage','Global shrinkage']:
            fig=app.heat(d,app.REF,14,grid)
            assert np.shape(fig.data[0].z)==((15,13) if grid=='Neighbour count' else (10,4))
    extended=dict(np.load(app.EXT))
    d=app.select(extended,'all','sym','all')
    assert d[app.REF].shape==(36,36)
    assert len(set(app.label(k) for k in d))==len(d)
    valid=app.select(extended,'all','sym','all',split=0)
    for cuts,points in zip(app.BANDS.values(),[[20,8,8],[14,8,14]]):
        rows=app.leaders(valid,d,cuts,np.maximum(d[app.REF],d[app.GLOB]))
        assert [row['pairs'] for row in rows]==[36*n for n in points]
        assert all(row['accuracy']<=row['maximum'] for row in rows)
    assert [r['choice'] for r in app.leaders(valid,d,(2000,6000),d[app.GLOB])]==['joint100_l0.5_a0.75','fusion0.4_b0','fusion0.4_b30']
    act=app.select(extended,'all','sym','active')
    np.testing.assert_allclose(act[app.REF],d[app.REF].reshape(3,3,4,36)[:,1:].reshape(24,36))
    f=app.refinements(d)
    assert len(f)==10
    assert f[f['Starting variant']==app.label(app.STABLE)]['Changed'].item()=='α'
    assert len(app.META['ten'])==10 and len(app.META['design'])==182
    for k in [app.REF,app.GLOB,app.STABLE]:
        np.testing.assert_allclose(d[k][:,:20],app.select(data,'all','sym','all')[k])
    assert np.sum(d[app.SHARED][:,:14]>d[app.REF][:,:14])==500
    assert np.sum(d[app.SHARED][:,20:]>d[app.REF][:,20:])==572
    fig=app.curve(d,[app.REF,app.SHARED],app.REF)
    assert list(fig.data[0].x)==list(range(100,2001,100))+list(range(2500,10001,500))
    combined=app.bundle_with_metrics()
    merged=app.select(combined,'all','sym','all')
    assert len(merged)==509==len({app.label(k) for k in merged})
    for name,g in app.EXPERIMENTS['groups'].items():
        assert len(g['ids'])==(15 if name.startswith('Class') else 11)
        assert app.sets(merged)[name]==[g['ref'],*g['ids']]
        for draw in (1,2,3):
            rep=app.select(combined,'all','clean','all',draw)
            assert len(rep)==106 and app.sets(rep)[name]==[g['ref'],*g['ids']]
        assert all(merged[k].shape==(36,36) for k in g['ids'])
    np.testing.assert_array_equal(d[app.REF],merged[app.REF])
    a=AppTest.from_file(str(HERE/'neighbour_ablations_tab.py'),default_timeout=25).run()
    assert not a.exception and len(a.get('plotly_chart'))==3
    assert a.selectbox(key='abl_case').value=='clean'
    a.segmented_control(key='abl_view').set_value('Accuracy vs. reference').run()
    a.selectbox(key='abl_case').select('sym').run()
    a.selectbox(key='abl_reference').select(app.BEST).run()
    assert not a.exception
    a.selectbox(key='abl_reference').select(app.REF).run()
    a.selectbox(key='abl_method').select('random').run()
    assert all(w.label!='Budget range' for w in a.segmented_control)
    assert len(a.selectbox(key='abl_detail').options)==36
    a.radio(key='abl_rule').set_value(list(app.BANDS)[1]).run()
    a.selectbox(key='abl_group').select('One change per leader').run()
    a.selectbox(key='abl_parent').select(app.STABLE).run()
    assert a.selectbox(key='abl_reference'+app.STABLE).value==app.STABLE
    for fam in a.selectbox(key='abl_group').options:
        a.selectbox(key='abl_group').select(fam).run()
        assert not a.exception,a.exception
        if fam in app.EXPERIMENTS['groups']:
            import json
            group=app.EXPERIMENTS['groups'][fam]
            assert a.selectbox(key='abl_reference'+fam).value==group['ref']
            spec=json.loads(a.get('plotly_chart')[0].proto.spec)
            assert spec['layout']['xaxis']['tickvals'][-1]==10000
            assert all(len(line['x'])==36 for line in spec['data'])
            assert not any('VAST' in line['name'] for line in spec['data'])
    a.selectbox(key='abl_reference').select('pool0').run()
    a.selectbox(key='abl_run').select(3).run()
    assert not a.exception and len(a.get('plotly_chart'))==2
    a.selectbox(key='abl_case').select('human').run()
    a.selectbox(key='abl_bank').select('imagenet50').run()
    assert not a.exception and 'CIFAR-100N · human' not in a.selectbox(key='abl_case').options
    a.segmented_control(key='abl_view').set_value('NPC filter · ImageNet50').run()
    assert not a.exception
    assert a.dataframe[0].value['Budgets won'].tolist()==['—','18/20','20/20']
    assert len(a.dataframe[1].value)==20
    at=a.dataframe[1].value.iloc[9]
    assert (at['Labeled'],at['AUM kept'],at['AUM classes'],at['CV kept'])==(1000,18,9,477)
    assert (at['LowBudgetAUM (%)'],at['Three-fold CV (%)'],at['Keep all (%)'])==(15.92,50.2,51.64)
    for c in ('sym20','sym30','sym40','clean'):
        a.selectbox(key='npc_diagnostic_case').select(c).run()
        assert not a.exception
    picks,report=app.fixed_blend_results(combined)
    assert picks=={'clean':'fusion0.4_b15','sym':'fusion0.4_b60','human':'fusion0.4_b30'}
    assert report['Original wins'].tolist()==['295/324','1,147/1,296','196/216']
    assert report['Repeat mean wins'].tolist()==['293/324','1,156/1,296','196/216']
    np.testing.assert_allclose(report['Repeat mean gain (pp)'],[.532,.510,.352])
    a.segmented_control(key='abl_view').set_value('Fixed blend').run()
    assert not a.exception and a.dataframe[0].value.equals(report)
    a.selectbox(key='fixed_case').select('sym20').run()
    a.selectbox(key='fixed_bank').select('simclr').run()
    a.selectbox(key='fixed_method').select('active').run()
    a.segmented_control(key='fixed_run').set_value('Both repeats').run()
    assert not a.exception and len(a.get('plotly_chart'))==1
    chart=json.loads(a.get('plotly_chart')[0].proto.spec)
    assert app.label(picks['sym'])==chart['data'][1]['name']
    assert len(chart['data'][1]['x'])==36
    a.segmented_control(key='abl_view').set_value('Pseudocode').run()
    assert not a.exception and 'Local' in a.markdown[-1].value
    print('Verified old and new grids, all budgets, leader filters, heatmaps and paired win counts.')

if __name__=='__main__':check()
