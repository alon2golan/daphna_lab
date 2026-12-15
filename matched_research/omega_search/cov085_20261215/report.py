"""Paired ImageNet50 results. Include only complete budget curves in each summary."""
from pathlib import Path
import pandas as pd

HERE = Path(__file__).resolve().parent
COLUMNS = ['condition','method','budget']
OLD = HERE.parent / 'adaptive_coverage/split_20261208/exports/imagenet50/accuracy.csv'
ARMS = ['uncovered_support','outer_bootstrap_support','inner_bootstrap_support',
        'hybrid_inner_lc5','hybrid_outer_lc5','radius_count','radius_outer_bootstrap',
        'radius_inner_bootstrap','radius_inner_lc5','radius_outer_lc5']


def load(folder=HERE):
    baseline = pd.read_csv(OLD)
    early = [pd.read_csv(f) for f in sorted((folder/'early').glob('*.csv'))]
    scores = [pd.read_csv(f) for f in sorted((folder/'trajectories').glob('*/accuracy.csv'))]
    if not early:
        raise SystemExit('Waiting for first 1NN results')
    raw = pd.concat(early, ignore_index=True)
    if scores:
        final = pd.concat(scores, ignore_index=True)
        assert final.seed.eq(0).all()
        assert set(zip(final.condition, final.annotation_sha256)) <= set(zip(baseline.condition,baseline.annotation_sha256))
        raw = raw.rename(columns={'one_nn':'early_nn'}).merge(
            final,on=COLUMNS+['membership_key'],how='left',validate='1:1')
        assert raw.mlp.count()==len(final)
        raw['one_nn'] = raw.one_nn.fillna(raw.early_nn)
    else:
        raw['mlp'] = float('nan')
    assert not raw.duplicated(COLUMNS).any()
    assert raw.budget.isin(range(100,2001,100)).all()
    assert raw.groupby(['condition','method']).size().eq(20).all()
    match = raw[raw.method=='maxherding'].merge(baseline,on=COLUMNS+['membership_key'])
    assert len(match)==sum(raw.method=='maxherding')
    assert (match.one_nn_x-match.one_nn_y).abs().max() < 0.1 or match.empty
    return raw


def summarize(raw, end=1400):
    d = raw[raw.budget<=end].copy()
    d['regime']=d.condition.str.replace(r'[0-9]+','',regex=True)
    d['parent']=d.method.map(lambda a:'probcover' if a.startswith('radius_') else 'maxherding')
    keys=['condition','budget','parent']
    cols=['mlp','one_nn','membership_key']
    matched=d[d.method.isin(ARMS)].merge(d.rename(columns={'method':'ref'}).assign(parent=d.method)[keys+cols],
                                        on=keys,suffixes=('','_ref'),validate='many_to_one')
    start=matched.query('budget==100')
    assert start.membership_key.eq(start.membership_key_ref).all()
    rows=[]
    for metric in ['one_nn','mlp']:
        matched['delta']=(matched[metric]-matched[metric+'_ref']).round(6)
        for (method,regime),g in matched.groupby(['method','regime']):
            g=g[g.groupby('condition').delta.transform('count').eq(end//100)]
            if g.empty:
                continue
            rows.append(dict(method=method,regime=regime,metric=metric,n=len(g),
                             wins=(g.delta>0).sum(),gain=g.delta.mean()))
    return pd.DataFrame(rows)


if __name__=='__main__':
    raw=load()
    if len(raw)==2160 and raw.mlp.notna().all():
        # Publish a full native snapshot only when all 12 methods have both readouts.
        assert set(raw.method)==set(ARMS)|{'probcover','maxherding'}
        assert raw.groupby(['condition','budget']).method.nunique().eq(12).all()
        fields=COLUMNS+['seed','annotation_sha256','membership_key','mlp','one_nn']
        assert not raw[fields].isna().any().any()
        target=HERE/'accuracy.csv'
        raw[fields].sort_values(COLUMNS).to_csv(target.with_suffix('.tmp'),index=False,float_format='%.6f')
        target.with_suffix('.tmp').replace(target)
    basic = raw[raw.method.isin(['maxherding','probcover','uncovered_support','radius_count'])]
    if len(basic) == 720:
        original = pd.read_csv(HERE.parent / 'radius_screen_20261212/imagenet50/accuracy.csv')
        check = basic.query("method=='probcover' and budget<=1400").merge(
            original.query("method=='pc_r085'"), on=['condition','budget','membership_key'], validate='1:1')
        assert len(check)==126 and (check.one_nn_x-check.one_nn_y).abs().max()<0.1
        target=HERE/'basic.csv'
        basic[COLUMNS+['membership_key','mlp','one_nn']].sort_values(COLUMNS).to_csv(
            target.with_suffix('.tmp'),index=False,float_format='%.6f')
        target.with_suffix('.tmp').replace(target)
    print('1NN',len(raw),'MLP',raw.mlp.count(),'of 2160')
    for end in (1400,2000):
        table=summarize(raw,end)
        table.to_csv(HERE/f'paired_{end}.csv',index=False,float_format='%.5f')
        if end==1400 and not table.empty:
            print(table[table.method.str.contains('outer_bootstrap')].round(3).to_string(index=False))
