"""Check every recorded kernel gain and the actual Streamlit traces."""
from pathlib import Path
import sys
import pandas as pd
import numpy as np
from streamlit.testing.v1 import AppTest

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from vast_herding_dashboard_20261120 import cover_chance_panel as p
from vast_herding_dashboard_20261120.test_direction_panel import figure


def check():
    q,h,pick=p.data()
    assert pick=='poisson'
    a=pd.read_csv(p.ev.ROOT/'cover_chance_summary.csv')
    d=pd.read_csv(p.ev.ROOT/'ball_repair_summary.csv')
    extra=pd.read_csv(p.ev.ROOT/'chance_transfer_summary.csv').assign(kernel='shared')
    mlp=pd.read_csv(p.ev.ROOT/'cover_chance_mlp_summary.csv').assign(kernel='shared')
    pieces=pd.read_csv(p.ev.ROOT/'overlap_parts_summary.csv').assign(kernel='shared')
    neural=pd.read_csv(p.ev.ROOT/'overlap_parts_mlp_summary.csv').assign(kernel='shared')
    all_rows=pd.concat([a,d,extra,mlp,pieces,neural],ignore_index=True)
    for (metric,k,n),part in all_rows.groupby(['metric','kernel','limit']):
        v=h if metric=='MLP' else q[k]
        v=v[v.budget.le(n)]
        for (m,r),g in part.groupby(['method','reference']):
            pkey=p.PARENTS[k] if r=='unit' and k!='shared' else r
            delta=(v[m]-v[pkey]).round(6)
            grp=delta.groupby([v.bank,v.condition])
            order=g.set_index(['bank','condition']).sort_index()
            assert grp.count().reindex(order.index).eq(n//100).all()
            np.testing.assert_array_equal(grp.apply(lambda d:d.gt(0).sum()).reindex(order.index),order.wins)
            np.testing.assert_allclose(grp.mean().reindex(order.index),order.mean_pp,atol=1e-6)
    intervals=pd.read_csv(p.ev.ROOT/'chance_intervals.csv')
    assert len(intervals)==15 and intervals.draws.eq(2000).all()
    t=intervals.query("condition=='clean' and reference=='reselected'")
    assert t.wins.sum()==40 and t.valid_wins.sum()==39
    splits=p.half_data()
    rep=pd.read_csv(p.ev.ROOT/'half_pool_summary.csv')
    for (b,c,i,head),part in rep.groupby(['bank','condition','half','metric']):
        v=splits[splits.bank.eq(b)&splits.condition.eq(c)&splits.half.eq(i)&splits.metric.eq(head)]
        for r in part.itertuples():
            diff=(v[r.method]-v[r.reference]).round(6)
            assert len(diff)==r.n==14 and diff.gt(0).sum()==r.wins
            assert abs(diff.mean()-r.mean_pp)<1e-6
    app=AppTest.from_file(str(HERE/'coverherding_ablation_tab.py'),default_timeout=75).run()
    app.segmented_control(key='cova_study').set_value('Ball weights').run()
    assert not app.exception and len(app.dataframe)==2
    assert len(app.get('plotly_chart'))==2
    for i,v in enumerate([h,q['shared']]):
        u=v[v.bank.eq('byol')&v.condition.eq('clean')].sort_values('budget')
        figure(app,p.NAMES[pick],u[pick],i)
    app.segmented_control(key='cova_view').set_value('Accuracy vs. reference').run()
    for b,c,k in [('byol','clean','shared'),('imagenet50','sym50','pc'),('simclr','cifar100n','mh'),
                  ('barlow','asym30','shared'),('moco','clean','shared'),('imagenet50','clean','shared')]:
        app.selectbox(key='cc_bank').set_value(b).run()
        app.selectbox(key='cc_case').set_value(c).run()
        app.selectbox(key='cc_kernel').set_value(k).run()
        assert not app.exception,app.exception
        for m in [pick,'repair'] if k!='shared' else [pick]:
            if k!='shared':
                app.radio(key='cc_group').set_value('Ball agreement' if m=='repair' else 'Count representatives').run()
            r='originals' if k=='shared' else p.PARENTS[k]
            app.selectbox(key='direction_ref_cc_'+k).set_value(r).run()
            u=q[k][q[k].bank.eq(b)&q[k].condition.eq(c)].sort_values('budget')
            figure(app,p.NAMES[m],u[m]-u[r],-1)
            if k=='shared' and b in p.ev.FOCUS and c=='clean':
                v=h[h.bank.eq(b)&h.condition.eq(c)].sort_values('budget')
                figure(app,p.NAMES[m],v[m]-v[r],0)
    app.radio(key='cc_parts').set_value('Overlap components').run()
    for i,frame in enumerate([h,q['shared']]):
        v=frame[frame.bank.eq('imagenet50')&frame.condition.eq('clean')].sort_values('budget')
        figure(app,p.NAMES['variance'],v.variance-v.originals,i)
        if i==1:figure(app,p.NAMES['squared'],v.squared-v.originals,i)
    app.radio(key='cc_pool').set_value('Disjoint halves').run()
    for b,c,i in [('byol','cifar100n',1),('simclr','clean',0),('imagenet50','clean',1)]:
        app.selectbox(key='chalf_bank').set_value(b).run()
        app.selectbox(key='chalf_case').set_value(c).run()
        app.selectbox(key='chalf_half').set_value(i).run()
        app.selectbox(key='direction_ref_chalf').set_value('sweep').run()
        assert not app.exception,app.exception
        v=splits[splits.bank.eq(b)&splits.condition.eq(c)&splits.half.eq(i)&splits.metric.eq('one_nn')]
        figure(app,p.NAMES['poisson'],v.poisson-v.sweep)
    app.segmented_control(key='cova_view').set_value('Pseudocode').run()
    assert not app.exception and 'Why Poisson share?' in app.markdown[-1].value
    print('Verified',len(all_rows),'summary rows, MLP, intervals, 5 banks, 3 kernels and live app traces')


if __name__=='__main__':
    check()
