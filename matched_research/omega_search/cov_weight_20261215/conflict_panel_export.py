"""One row per actual noise draw, condition, bank and budget. Never impute a control."""
import numpy as np
import pandas as pd
from radius_repeats import KEY, LEAD, BANKS, HERE, ORIGINAL, FINE, frozen, match
from conflict_grid import BKEY, M, P, comparisons


def originals():
    t=frozen('conflict_repeat_trials')
    pair=t.pivot(index=KEY+['annotation_sha256'],columns='method',values='one_nn').reset_index()
    assert len(pair)==580
    refs=['maxherding','uherding','published','fine_pc','npc','originals','budget_oracle']
    q=pair.merge(comparisons()[BKEY+refs],on=BKEY,validate='one_to_one')
    raw=pd.concat([frozen('scale_scores_'+b) for b in BANKS],ignore_index=True)
    fixed=raw[raw.method.eq('plain')&raw.radius.eq(raw.bank.map(ORIGINAL))]
    assert len(fixed)==580
    keys=BKEY+['annotation_sha256']
    q=q.merge(fixed[keys+['one_nn']].rename(columns={'one_nn':'probcover'}),on=keys,validate='one_to_one')
    assert len(q)==580
    init=q[q.budget.eq(100)]
    for m in [P,M]:
        np.testing.assert_allclose(init[m],init.probcover,atol=1.e-6)
    q=q.rename(columns={'published':'released_uherding','fine_pc':'fine',
                        'originals':'tuned','budget_oracle':'adversarial'})
    q['panel']='original'
    q['n_u']=1+q.released_uherding.notna().astype(int)
    return q


def repeats():
    t=frozen('conflict_grid_trials')
    d=t[t.budget.le(1400)].pivot(index=KEY+['annotation_sha256'],columns='method',values='one_nn').reset_index()
    q=match().merge(d,on=KEY,validate='one_to_one')
    assert len(q)==1708
    np.testing.assert_allclose(q[P],q[LEAD],atol=1.e-6)
    q['panel']='repeat'
    q['npc']=np.nan
    return q



def check_mlp(main):
    # Replay exactly the historical CPU checkpoints. The repeat rule has no MLP runs.
    h=frozen('cpu_pairs')
    h=h[h.method.eq(LEAD)]
    primary=frozen('conflict_repeat_trials').query("method==@P")
    keys=BKEY+['annotation_sha256','seed']
    a=h.merge(primary[keys+['membership_key']],on=keys+['membership_key'],validate='one_to_one')
    refs=[]
    units=frozen('conflict_control_cpu')
    for b in BANKS:
        raw=frozen('scale_scores_'+b)
        r=raw[raw.method.eq('plain')&raw.radius.eq(ORIGINAL[b])]
        for c in h[h.bank.eq(b)].condition.unique():
            raw_head=units[units.bank.eq(b)&units.condition.eq(c)]
            refs.append(raw_head.merge(r[keys+['membership_key']],on=keys+['membership_key'],validate='one_to_one'))
    ctrl=pd.concat(refs,ignore_index=True)
    checked=a.merge(ctrl[keys+['cpu_mlp']],on=keys,suffixes=('','_unit'),validate='one_to_one')
    np.testing.assert_allclose(checked.cpu_mlp_unit,checked.baseline,atol=1e-5)
    np.testing.assert_allclose(checked.cpu_mlp-checked.baseline,checked.gain,atol=1e-5)
    check=main.merge(checked[BKEY+['annotation_sha256','gain']],on=BKEY+['annotation_sha256'],validate='one_to_one')
    assert len(h)==len(check)==51
    assert set(check.budget)=={400,800,1400}
    check[BKEY+['annotation_sha256',P,'probcover','gain']].to_csv(HERE/'conflict_heads.csv',index=False,float_format='%.7f')


def export():
    main=originals()
    check_mlp(main)
    observed=repeats()
    t=pd.concat([main,observed[main.columns]],ignore_index=True)
    assert len(t)==2288 and not t.duplicated(KEY+['panel']).any()
    assert t.groupby(['bank','condition','draw']).annotation_sha256.nunique().eq(1).all()
    human=t[t.condition.eq('cifar100n')&t.budget.le(1400)]
    # Refit U-Herding controls can have different histories, as checked separately
    # against the archived order hashes by test_conflict_panel.py.
    for m in [P,M,'probcover','maxherding','fine']:
        assert human.groupby(BKEY)[m].nunique().eq(1).all(),m
    for m in [P,M]:
        np.testing.assert_allclose(t.loc[t.budget.eq(100),m],t.loc[t.budget.eq(100),'probcover'],atol=1.e-6)
    assert (t.adversarial>=t.tuned-1.e-6).all()
    assert (t.tuned>=t.probcover-1.e-6).all()
    for b in BANKS:
        print(b,t[t.bank.eq(b)].groupby('panel').size().to_dict())
    t.to_csv(HERE/'conflict_panel.csv',index=False,float_format='%.7f')


if __name__=='__main__':export()
