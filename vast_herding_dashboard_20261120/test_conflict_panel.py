"""Recheck the five-draw controls, original memberships and UI against raw acquisitions."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from vast_herding_dashboard_20261120 import conflict_panel as panel
from vast_herding_dashboard_20261120.test_mass_panel import figure,gains


def check():
    data=panel.read()
    root=panel.study.ROOT
    repeated=data[data.panel.eq('repeat')]
    original=data[data.panel.eq('original')]
    for tag,raw in [('conflict_repeat',original),('conflict_grid',repeated)]:
        t=pd.read_csv(root/(tag+'_trials.csv'),dtype={'draw':str})
        heads=t.pivot(index=panel.KEY+['draw','annotation_sha256'],columns='method',values='one_nn').reset_index()
        a=raw.merge(heads,on=panel.KEY+['draw','annotation_sha256'],validate='one_to_one')
        assert len(a)==len(raw)
        for m in panel.ARMS:np.testing.assert_allclose(a[m+'_x'],a[m+'_y'],atol=1e-6)
        g=raw.groupby(panel.KEY,as_index=False).mean(numeric_only=True)
        if tag=='conflict_repeat':
            g=g.assign(originals=g.tuned,with_npc=g[['tuned','npc']].max(axis=1),
                       budget_oracle=g.adversarial,published=g.released_uherding,fine_pc=g.fine)
        gains(g,pd.read_csv(root/(tag+'_summary.csv')))
    fixed=pd.read_csv(root/'locked_u_scores.csv')
    changes=[]
    for b in ['byol','simclr']:
        d=pd.concat([panel.cov.encoder_results(b,.65).query('method=="uherding"'),
                     panel.cov.released_scores(b).assign(method='released_uherding')])
        d=d[d.condition.eq('cifar100n') & d.budget.le(1400)]
        g=d.merge(fixed[fixed.bank.eq(b)],on=['method','budget','condition','annotation_sha256','seed'],
                  validate='one_to_one')
        assert len(g)==28
        same=g.membership_key_x.eq(g.membership_key_y)
        np.testing.assert_allclose(g.loc[same,'one_nn_x'],g.loc[same,'one_nn_y'],atol=1e-6)
        changes.append((~same).sum())
    assert sum(changes)==37
    totals=panel.regimes(repeated)
    core=totals[(totals.Regime=='Symmetric 20–50%')&(totals.Method=='Closer disagreement')].iloc[0]
    assert core['Fixed radii']=='149/168 (+3.65)' and core['Seven radii']=='140/168 (+3.12)'
    mlp=panel.head_check(data)
    assert mlp.loc[mlp.Regime.eq('Symmetric 20–50%'),'MLP vs. ProbCover'].item()=='1/36 (-2.58)'
    for link,group in [('closer-pairs','repeat'),('repeat-discount','original')]:
        app=AppTest.from_file(str(HERE/'coverherding_ablation_tab.py'),default_timeout=55)
        app.query_params['study']=link
        app.run()
        assert not app.exception and len(app.dataframe)==4,app.exception
        assert app.segmented_control(key='pairs_panel').value==group
        assert len(app.dataframe[2].value)==(26 if group=='repeat' else 29)
        for b,c in [('byol','sym20'),('imagenet50','asym50'),('simclr','cifar100n')]:
            app.selectbox(key='pairs_bank').select(b).run()
            app.selectbox(key='pairs_case_'+group).select(c).run()
            assert not app.exception,app.exception
            g=data[(data.panel==group)&(data.bank==b)&(data.condition==c)].groupby('budget').mean(numeric_only=True)
            if group=='repeat' and c=='asym50':
                assert len(app.warning)==1
                assert not any('U-Herding' in n for n in app.selectbox(key='pairs_ref_repeat').options)
            for m,n in panel.ARMS.items():figure(app,n,g[m]-g.tuned)
        app.segmented_control(key='cova_view').set_value('Accuracy').run()
        figure(app,panel.ARMS[panel.NEW],g[panel.NEW])
    print('Verified 2,288 paired budgets, all reports, human order differences and both live routes.')


if __name__=='__main__':check()
