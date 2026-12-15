"""Replay both graph views against raw pairs, including the original NPC filtering."""
from pathlib import Path
import sys
import json
import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from vast_herding_dashboard_20261120 import transfer_panel as ui
from vast_herding_dashboard_20261120.test_covherding_nine import numbers


def check():
    raw=ui.read_scores()
    fits=ui.read_mlp(raw)
    grid=pd.read_csv(ui.ROOT/'transfer_summary.csv')
    npc=pd.read_csv(ui.ROOT.parent/'classifier_grid_20261212/npc/accuracy.csv')
    ref=npc.merge(raw,on=['bank','budget','condition'],validate='one_to_one')
    assert len(ref)==len(npc)==975
    np.testing.assert_allclose(ref.one_nn,ref.npc,atol=1e-5)
    for (bank,c),t in raw[raw.budget.le(1400)].groupby(['bank','condition']):
        score=grid[grid.bank.eq(bank)&grid.condition.eq(c)&grid.limit.eq(1400)]
        for r in score.itertuples():
            if r.reference=='plus_npc':v=t[['prior_best3','npc']].max(axis=1)
            elif r.reference in ('best3','all'):v=t['prior_'+r.reference]
            else:v=t[r.reference]
            d=(t[r.method]-v).round(6)
            assert len(d)==14 and d.gt(0).sum()==r.wins and d.eq(0).sum()==r.ties
            assert abs(d.mean()-r.mean_pp)<1e-6
    for c in ui.conditions('byol'):
        assert len(ui.card(raw,c,ui.PRIMARY))==5-int(c=='cifar100n')
    app=AppTest.from_file(str(HERE/'coverherding_ablation_tab.py'),default_timeout=35).run()
    app.segmented_control(key='cova_study').set_value('Five-bank comparison').run()
    assert not app.exception and len(app.dataframe)==6
    app.segmented_control(key='cova_view').set_value('Accuracy vs. reference').run()
    for label,bank in ui.cov.BANKS.items():
        app.selectbox(key='cov5_bank').select(label).run()
        assert not app.exception
        cpu,nn=[json.loads(p.proto.spec)['data'] for p in app.get('plotly_chart')]
        assert len(cpu)==5+int(bank in ("moco","imagenet50")) and len(nn)==7+int(bank in ("moco","imagenet50"))+int(bank in ui.plots.BANKS.values())+int(bank=='byol')
        t=raw[raw.bank.eq(bank)&raw.condition.eq('clean')].sort_values('budget')
        f=fits[fits.bank.eq(bank)&fits.condition.eq('clean')].pivot(index='budget',columns='method',values='cpu_mlp')
        assert nn[-3]['legendgroup']==cpu[-2]['legendgroup']==ui.ARMS[ui.PRIMARY]
        assert list(nn[-3]['x'])==ui.cov.BUDGETS and list(cpu[-2]['x'])==ui.HORIZON
        np.testing.assert_allclose(numbers(nn[-3]['y']),t.cold_source-t.plain,atol=1e-5)
        np.testing.assert_allclose(numbers(cpu[-2]['y']),f.cold_source-f.plain,atol=1e-5)
        assert nn[-2]['legendgroup']==cpu[-1]['legendgroup']==ui.ARMS[ui.MUTUAL]
        np.testing.assert_allclose(numbers(nn[-2]['y']),t.mutual_source-t.plain,atol=1e-5)
        np.testing.assert_allclose(numbers(cpu[-1]['y']),f.mutual_source-f.plain,atol=1e-5)
    app.radio(key='cov5_score').set_value(ui.MUTUAL).run()
    assert not app.exception
    table=app.dataframe[0].value
    assert sum(int(v.split('/')[0]) for v in table['Before finer sweep'])==62
    assert sum(int(v.split('/')[0]) for v in table['Best of three'])==47
    assert sum(int(v.split('/')[0]) for v in table['Also with Fermat'])==33
    app.multiselect(key='cov5_extra').set_value(['fermat2','fermat3_self','first5_source']).run()
    assert not app.exception and len(json.loads(app.get('plotly_chart')[1].proto.spec)['data'])==12
    app.selectbox(key='cov5_case').set_value('asym50').run()
    assert not app.exception and len(app.get('plotly_chart'))==1
    app.selectbox(key='cov5_bank').select(ui.NAMES['moco']).run()
    app.selectbox(key='cov5_case').set_value('cifar100n').run()
    assert not app.exception and len(app.get('plotly_chart'))==2 and len(app.dataframe[0].value)==4
    app.segmented_control(key='cova_view').set_value('Pseudocode').run()
    assert not app.exception and 'Graph agreement' in app.markdown[-1].value
    print('Checked original retained NPC scores, all 49 grids, 672 CPU fits, five banks and graph views.')

if __name__=='__main__':check()
