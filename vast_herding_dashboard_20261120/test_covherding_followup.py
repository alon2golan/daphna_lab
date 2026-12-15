"""Test the measured human CPU panel, NPC guards and sensitivity views."""
from pathlib import Path
import sys
import json
import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from vast_herding_dashboard_20261120 import covherding_followup as f
from vast_herding_dashboard_20261120.test_covherding_nine import numbers


def bad(df,old=None):
    try:
        f.validate_pairs(df,old)
    except ValueError:
        return
    raise AssertionError("accepted invalid pair")


def test_controls(raw):
    from tempfile import TemporaryDirectory
    with TemporaryDirectory() as folder:
        temp=Path(folder)
        dest=temp/'scores'
        dest.mkdir()
        jobs=json.loads((f.ROOT/'controls/tasks.json').read_text())
        (temp/'tasks.json').write_text(json.dumps(jobs))
        raw.to_csv(temp/'locked_scores.csv',index=False)
        assert f.accept_controls(temp,temp)==0
        # Temporary test fixture for the fixed human vector only.
        h=jobs[0]
        assert h['condition']=='cifar100n'
        base=raw[raw.bank.eq(h['bank']) & raw.condition.eq(h['condition']) &
                 raw.method.eq('probcover') & raw.budget.le(1400)]
        for i,method in enumerate(['uherding','released_uherding']):
            file=dest/('00_'+method+'.csv')
            base.assign(method=method).to_csv(file,index=False)
            assert f.accept_controls(temp,temp)==i+1
            assert (temp/'locked_u.csv').exists()==bool(i)
        confirmed=(temp/'locked_u.csv').read_bytes()
        base.assign(method=method,one_nn=1.).to_csv(file,index=False)
        try:
            f.accept_controls(temp,temp)
        except ValueError:
            pass
        else:
            raise AssertionError('Overwrote verified U-Herding scores')
        assert (temp/'locked_u.csv').read_bytes()==confirmed


def test():
    app=AppTest.from_file(str(HERE/'coverherding_ablation_tab.py'),default_timeout=35).run()
    assert not app.exception
    assert 'pc_closer_every_vote' in app.multiselect(key='cova_methods3').value
    results=pd.read_csv(f.ROOT/'locked.csv')
    table=f.closer_summary(results)
    assert table.Symmetric.tolist()==['50/56 (+4.77)','52/56 (+2.51)','49/56 (+5.66)']
    assert table.Asymmetric.tolist()==['37/56 (+1.02)','40/56 (+0.62)','33/56 (+1.36)']
    try:
        f.closer_summary(pd.concat([results,results]))
    except ValueError:
        pass
    else:
        raise AssertionError('Repeated score panel incorrectly permitted')
    raw=pd.read_csv(f.ROOT/'locked_scores.csv',dtype={'draw':str})
    test_controls(raw)
    mech=pd.read_csv(f.ROOT/'mechanism.csv')
    for bank in f.BANKS.values():
        cases=f.cov.SYNTHETIC+([] if bank=='imagenet50' else ['cifar100n'])
        for c in cases:
            m=f.mechanism_table(mech,bank,c)
            assert len(m)==3
            np.testing.assert_allclose(m['Source class matches (%)']-m['Lost (pp)']+m['Gained (pp)'],m['Accuracy (%)'],atol=1e-5)
    for badmechanism in [mech.assign(accuracy=-1),pd.concat([mech,mech]),mech.assign(harm=0.)]:
        try:
            f.mechanism_table(badmechanism,'byol','sym40')
        except ValueError:
            pass
        else:
            raise AssertionError("Invalid diagnostic accepted")
    for bank in f.BANKS.values():
        for case in f.cov.SYNTHETIC:
            d=f.paired_gains(raw,bank,case)
            for cap in [1400,2000]:
                mean=d.loc[:cap].mean(axis=1).round(6)
                row=results.query('bank==@bank and condition==@case and reference=="best2" and cap==@cap').iloc[0]
                assert mean.gt(0).sum()==row.wins and mean.eq(0).sum()==row.ties
                assert abs(mean.mean()-row.mean_pp)<1e-6
    for broken in [raw.iloc[1:],raw.assign(annotation_sha256="x"),pd.concat([raw,raw])]:
        try:
            f.paired_gains(broken,'byol','asym20')
        except ValueError:
            pass
        else:
            raise AssertionError("Invalid locked plot data")
    app.segmented_control(key='cova_study').set_value('CIFAR-100N · all references').run()
    app.segmented_control(key='cova_view').set_value('Accuracy vs. reference').run()
    for label,bank in list(f.BANKS.items())[:2]:
        app.selectbox(key='ch_hbank').select(label).run()
        assert not app.exception
        w=f.human_results(bank)
        table=f.human_table(w)
        assert len(table)==28
        assert set(table.Method).isdisjoint(set(table.Reference))
        for metric,title in [('one_nn','Cosine 1NN'),('cpu_mlp','CPU MLP')]:
            matrix=w.pivot(index='budget',columns='method',values=metric)
            refs=matrix.drop(columns=list(f.CANDIDATES)).max(axis=1)
            for m in f.CANDIDATES:
                row=table[table.Method.eq(f.HUMAN[m]) & table.Evaluation.eq(title) & table.Reference.eq('Best including NPC')].iloc[0]
                # One test image is 0.01 pp here. Treat binary rounding at 100 as a tie.
                assert row.Wins==(matrix[m]-refs).gt(1e-6).sum()
        for plot,field in zip(app.get('plotly_chart'),['cpu_mlp','one_nn'],strict=True):
            spec=json.loads(plot.proto.spec)
            matrix=w.pivot(index='budget',columns='method',values=field)
            assert len(spec['data'])==len(f.HUMAN)==7
            for line,m in zip(spec['data'],f.HUMAN,strict=True):
                assert line['x']==f.HORIZON and line['legendgroup']==f.HUMAN[m]
                np.testing.assert_allclose(numbers(line['y']),matrix[m]-matrix['probcover'],atol=1e-6)
    app.segmented_control(key='cova_study').set_value('NPC · rejected centers').run()
    app.selectbox(key='cova_npcbank').select('ImageNet50 · BYOL').run()
    app.radio(key='cova_npcr').set_value(.85).run()
    assert not app.exception and len(app.dataframe)>=1
    # Artificial paired records for validation only. Never placed in the dashboard data.
    t=pd.read_csv(f.ROOT/'archive_native.csv')
    t=t[(t.bank=='byol')&(t.method=='probcover')&(t.condition=='sym20')&t.budget.le(1400)]
    first=t.assign(method='unit',radius=.65,npc_linear=50.,kept=1,selected_hash='c'*64,mask_hash='d'*64)
    both=pd.concat([first,first.assign(method='discount')])
    ok=f.validate_pairs(both)
    assert len(ok)==28
    bad(both.iloc[1:])
    bad(pd.concat([both,both]))
    bad(both.assign(radius=.85))
    bad(both.assign(annotation_sha256='a'*64))
    bad(both.assign(kept=0))
    bad(both.assign(mask_hash='b'*64),ok)
    bad(pd.concat([first,first.assign(method='discount',selected_hash='a'*64)]))
    print("Checked all CPU and 1NN human-label curves, both NPC radius choices and unmatched-record safeguards.")


if __name__=='__main__':test()
