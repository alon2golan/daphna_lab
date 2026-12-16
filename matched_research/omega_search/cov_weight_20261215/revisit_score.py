"""Test the frozen vote schedules on matched examples. No new selection in this file."""
import sys

import numpy as np
import pandas as pd
from revisit import HERE, BANKS, FIXED, sha, inputs, RULES, CONTROL, history, cases, shortlist
from revisit_cpu import RADII, arm
from noise_transfer import score
from class_report import stats, comparisons
from transfer_cpu_report import PAIR
from noise_report import KEY


def compute(b):
    x,test,truth,eligible,y,_,_,_,_,ann = inputs(b)
    assert b=='imagenet50' or 'cifar100n' in y
    pins = pd.concat([pd.read_csv(HERE/f'revisit_{s}_lock.csv') for s in ('pilot','full')])
    pins = pins[pins.bank.eq(b)].set_index(['condition','method'])
    ctrl = pd.read_csv(HERE/f'represented_{b}.csv')
    ctrl = ctrl.drop(columns='prototype')
    rows = []
    winner = shortlist()
    for c,v in y.items():
        stage = 'pilot' if c in cases(b) else 'full'
        parent = history(b,c,'fine_pc')
        match = history(b,c,'missing_class')
        for m in (RULES if stage=='pilot' else [winner]):
            pin = pins.loc[c,m]
            ids = history(b,c,m,stage)
            assert pin.order_digest==sha(ids) and pin.annotation_sha256==ann[c][1]
            for row in score(b,c,m,FIXED[b],ids,parent,eligible,v,ann,x,test,truth):
                n = row['budget']
                row['changed_missing'] = len(np.setdiff1d(ids[:n],match[:n]))
                rows.append(row)
        print(b,c,len(rows),flush=True)
    trial = pd.DataFrame(rows)
    if b in RADII:
        if b=='byol':
            pc = pd.read_csv(HERE/'vote_pc65.csv').drop(columns='cpu_mlp')
        else:
            pc = pd.read_csv(HERE/f'scale_scores_{b}.csv').query('method=="plain" and radius==850')
        pc = pc.assign(method='previous_pc',radius=RADII[b]/1000)
        old = arm(b,'clean','previous_pc',eligible)
        for r in pc.itertuples():
            from evidence import pilot
            s = old[:r.budget]
            assert pilot.membership(eligible[s],y[r.condition][s])==r.membership_key
            assert ann[r.condition][1]==r.annotation_sha256
        ctrl = pd.concat([ctrl,pc],ignore_index=True)
    check = ctrl[ctrl.method.eq('fine_pc')]
    match = trial[trial.budget.eq(100)].merge(check,on=KEY+['seed','annotation_sha256','membership_key'],
                                      validate='many_to_one')
    assert len(match)==len(pins)
    np.testing.assert_allclose(match.one_nn_x,match.one_nn_y,atol=1e-6)
    t = pd.concat([ctrl,trial],ignore_index=True)
    assert t.groupby(['bank','condition']).annotation_sha256.nunique().eq(1).all()
    assert not t.duplicated(KEY+['method']).any()
    t.to_csv(HERE/f'revisit_measured_{b}.csv',index=False,float_format='%.7f')


def paired():
    t = pd.concat([pd.read_csv(HERE/f'revisit_measured_{b}.csv') for b in BANKS],ignore_index=True)
    assert len(t)==3760 and t.seed.eq(0).all()
    valid = pd.concat([pd.read_csv(HERE/f'revisit_valid_{b}.csv') for b in BANKS])
    check = t.merge(valid,on=PAIR,validate='one_to_one')
    assert len(check)==len(valid)==896
    t.to_csv(HERE/'revisit_trials.csv',index=False,float_format='%.7f')
    valid.to_csv(HERE/'revisit_validation.csv',index=False,float_format='%.7f')
    return t


def summary(mlp=False):
    t = paired()
    ctrl = comparisons()
    z = t.pivot(index=KEY,columns='method',values='one_nn').reset_index()
    base = ctrl[KEY+['maxherding','uherding','published','originals','fine_pc','npc','with_npc','extended']]
    z = z.merge(base,on=KEY,validate='one_to_one',suffixes=('','_check'))
    np.testing.assert_allclose(z.fine_pc,z.fine_pc_check,atol=1e-6)
    assert len(z)==580 and z[shortlist()].notna().all()
    assert (z.previous_pc.dropna()<=z.originals[z.previous_pc.notna()]+1e-6).all()
    refs = ['originals','maxherding','uherding','fine_pc','previous_pc','disagreement','missing_class','two_limit']
    out = stats(z,'1NN',RULES,refs+['published','npc','with_npc','extended'],[1400,2000])
    if mlp:
        neural = pd.read_csv(HERE/'revisit_mlp.csv').pivot(index=KEY,columns='method',values='cpu_mlp').reset_index()
        neural['originals'] = neural[['maxherding','uherding','fine_pc','previous_pc']].max(axis=1)
        for (b,c),g in neural.groupby(KEY[:2]):
            for m in [shortlist(),'disagreement','missing_class','two_limit']:
                for r in refs:
                    if m==r or g[r].isna().any():continue
                    d = (g[m]-g[r]).round(6)
                    out.append(dict(bank=b,condition=c,method=m,reference=r,metric='MLP',limit=1400,
                                    wins=d.gt(0).sum(),ties=d.eq(0).sum(),n=len(d),mean_pp=d.mean()))
    df = pd.DataFrame(out)
    df.to_csv(HERE/'revisit_summary.csv',index=False,float_format='%.7f')
    a = z[z.budget.le(1400)]
    for i,g in a.groupby(['bank',a.condition.str.replace(r'\d+$','',regex=True)]):
        line = []
        for m in [shortlist(),'missing_class','disagreement']:
            d = (g[m]-g.originals).round(6)
            line.append(f'{m} {d.gt(0).sum()}/{len(d)} {d.mean():+.2f}')
        print(*i,*line)


if __name__=='__main__':
    for key in sys.argv[1:]:
        if key in ('summary','mlp'):
            summary(mlp=key=='mlp')
        else:
            compute(key)
