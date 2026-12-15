"""Verify untouched orders, replays and completeness before publishing new curves."""
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from schema import BASE, NORM, METRIC

HOME = Path(__file__).resolve().parent
sys.path.insert(0, str(HOME.parent / 'long_grid'))
from report import UI, BANKS, score, result

# Do not double count any previous setting in the leaderboard.
ARCHIVE = {
    'nrm_L_unit_unit_unit': BASE['L'], 'nrm_G_unit_unit_unit': BASE['G'],
    'nrm_L_unit_raw_unit': 'no_unit', 'nrm_L_raw_unit_unit': 'raw_inputs',
    'nrm_L_unit_unit_mean': 'no_proto_unit',
}
WINDOWS = {'100–10,000':slice(None), '100–2,000':slice(20),
           '2,500–6,000':slice(20,28), '6,500–10,000':slice(28,36)}


def build(norm_only=False):
    archive = dict(np.load(UI/'neighbour_extended.npz', allow_pickle=False))
    orders = pd.read_csv(HOME.parent/'long_grid/input_checks.csv')
    candidates = NORM if norm_only else {**NORM, **METRIC}
    names = {k:v for k,v in candidates.items() if k not in ARCHIVE}
    assert not set(names).intersection(archive['keys'])
    groups = {}
    for prefix, family in [('metric', 'Class covariance'), ('nrm', 'Unit normalization')]:
        for head, desc in [('L','Local'), ('G','Global')]:
            ids = [ARCHIVE.get(k,k) for k in candidates if k.startswith(f'{prefix}_{head}_')]
            if ids:
                groups[family+' · '+desc] = dict(ref=BASE[head], ids=[k for k in ids if k!=BASE[head]])
    extra = {'keys': np.array(list(names))}
    audit = []
    for b in BANKS:
        sha = orders[(orders.bank==b) & (orders.draw==0)].order_sha256.item()
        old = archive[b+'0']
        chunk = {}
        for i in range(12):
            tables = {}
            for head in 'LG':
                parts = ['norm_'+head+'_unit', 'norm_'+head+'_raw']
                if not norm_only:
                    parts += ['metric_'+head+'_unit']
                for part in parts:
                    with np.load(HOME/'counts'/b/f'{part}_{i}.npz',allow_pickle=False) as f:
                        assert f['order_sha'].item()==sha
                        for key in f.files:
                            if key=='order_sha':
                                continue
                            assert key not in tables
                            a = f[key]
                            assert a.shape==old.shape[2:] and a.dtype==np.int16
                            assert (a>=0).all() and (a<=archive[b+'_den']).all()
                            tables[key] = a
            assert tables.keys()==candidates.keys()
            for k in tables:
                chunk.setdefault(k,[]).append(tables[k])
        for k,ref in ARCHIVE.items():
            diff = np.stack(chunk[k]) - old[archive['keys'].tolist().index(ref)]
            for j,split in enumerate(('validation','test')):
                err = np.abs(diff[...,j])
                audit.append(dict(bank=b, key=k, original=ref, split=split, cells=err.size,
                                  disagreements=np.count_nonzero(err), max_correct_error=err.max()))
                assert err.max()<=1 and np.count_nonzero(err)<err.size*.02
        extra[b+'0'] = np.stack([np.stack(chunk[k]) for k in names])
    audit = pd.DataFrame(audit)
    print(audit.groupby('split')[['cells','disagreements']].sum().to_string())
    audit.to_csv(HOME/'replay.csv',index=False)
    combined = {**archive, **{k:np.concatenate([archive[k],v]) for k,v in extra.items()}}
    return combined, extra, dict(names=names, groups=groups)


def analyze(data, groups):
    records = []
    for case in ['clean','sym','human','sym20','sym30','sym40','sym50']:
        val,test = (score(data,0,case,i) for i in (0,1))
        for group,config in groups.items():
            ref = config['ref']
            for period,ix in WINDOWS.items():
                ids = config['ids']
                best = max(sorted(ids),key=lambda k:val[k][...,ix].mean())
                for k in ids:
                    diff = (test[k][...,ix]-test[ref][...,ix]).round(8)
                    records.append(dict(family=group,regime=case,period=period,key=k,reference=ref,
                                        validation=val[k][...,ix].mean(),pick=k==best,
                                        budgets_won=(diff.mean((0,1,2)).round(8)>0).sum(),
                                        budgets=diff.shape[-1],
                                        **result(test[k][...,ix],test[ref][...,ix])))
    df = pd.DataFrame(records)
    df.to_csv(HOME/'paired.csv',index=False,float_format='%.6f')
    print(df.query("pick and regime in ['clean','sym','human'] and period=='100–10,000'")[
        ['regime','key','gain','wins','pairs','budgets_won']].round(3).to_string(index=False))


if __name__=='__main__':
    preview = '--norm-only' in sys.argv
    data, extra, info = build(preview)
    analyze(data,info['groups'])
    if not preview:
        np.savez_compressed(UI/'class_metrics.npz', **extra)
        (UI/'class_metrics.json').write_text(json.dumps(info,indent=2,ensure_ascii=False)+'\n')
