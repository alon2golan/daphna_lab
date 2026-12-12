"""Join each new classifier to the pinned labels, budget, and registered controls."""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
LIB = ROOT.parent
KEY = ['condition','budget','seed','annotation_sha256']


def controls(bank):
    prior = LIB/'prototype_prior_diffusion_20261212'
    if bank.startswith('stl'):
        folder = LIB/'poisson_source_mass_20261212'
        panel = pd.read_csv(folder/'paired.csv').query(
            'bank == @bank and selector == "maxherding" and candidate == "mass" and reference == "registered"')
        anchor = pd.read_csv(folder/bank/'controls.csv')
    elif bank == 'fresh_simclr':
        panel = pd.read_csv(prior/'paired.csv').query('candidate == "primary" and reference == "full_external"')
        anchor = pd.read_csv(LIB/'prototype_asymmetric_20261211/fresh_simclr/accuracy.csv')
    else:
        panel = pd.read_csv(prior/'original/paired.csv').query(
            'bank == @bank and candidate == "global_prior" and reference == "full_external"')
        anchor = pd.read_csv(prior/'original'/bank/'accuracy.csv')
    return panel[KEY+['reference_accuracy','winning_reference']], anchor[KEY+['membership_key','local','global']]


def report():
    parts = []
    for path in sorted(ROOT.glob('*/accuracy.csv')):
        raw = pd.read_csv(path)
        bank = path.parent.name
        panel, anchor = controls(bank)
        a = raw.merge(anchor,on=KEY+['membership_key'],validate='many_to_one')
        assert len(a) == len(raw)
        original_head = a['local'].where(a['head'].eq('local'),a['global'])
        assert ((a['anchor']-original_head).abs() <= 100/a.test_count+1e-6).all()
        a = a.merge(panel,on=KEY,how='left',validate='many_to_one')
        metrics = {'original_head':'anchor','uncorrected_peers':'peers','liang_cosine':'liang',
                   'liang_euclidean':'liang_euclidean','registered_external':'reference_accuracy'}
        for title, column in metrics.items():
            temp = a.dropna(subset=[column]).copy()
            temp['candidate_accuracy'] = temp['contrast']
            temp['reference_accuracy'] = temp[column]
            temp['delta_pp'] = (temp['candidate_accuracy']-temp['reference_accuracy']).round(6)
            temp['candidate'] = temp['head']+'_peer_contrast'
            temp['reference'] = title
            if title != 'registered_external':
                temp['winning_reference'] = title
            parts.append(temp[['bank','draw','test_count','membership_key',*KEY,'candidate','reference',
                               'winning_reference','candidate_accuracy','reference_accuracy','delta_pp']])
    paired = pd.concat(parts, ignore_index=True)
    assert not paired.duplicated(['bank','candidate','reference','draw',*KEY]).any()
    paired.to_csv(ROOT/'paired.csv',index=False,float_format='%.6f')
    regimes = paired.condition.str.replace(r'^(a?sym)\d+$',r'\1',regex=True)
    stat = paired.assign(regime=regimes).groupby(['bank','regime','candidate','reference']).delta_pp.agg(
        cells='size', wins=lambda a:(a>0).sum(), ties=lambda a:(a==0).sum(), mean_pp='mean').reset_index()
    stat.to_csv(ROOT/'summary.csv',index=False,float_format='%.6f')
    table = ['| Dataset and features | Labels | Original prototype | Peer agreement alone | Liang cosine | Registered external panel |',
             '|---|---|---:|---:|---:|---:|']
    names = dict(fresh_simclr='CIFAR-100 SimCLR, fresh draw',stl21='STL-10 SimCLR, draw 21',stl22='STL-10 SimCLR, draw 22',
                 byol='CIFAR-100 BYOL',simclr='CIFAR-100 SimCLR',imagenet50='ImageNet50 BYOL')
    for (bank,regime), group in stat[stat.candidate.eq('local_peer_contrast')].groupby(['bank','regime']):
        rows = group.set_index('reference')
        entries = []
        for col in ('original_head','uncorrected_peers','liang_cosine','registered_external'):
            if col in rows.index:
                v = rows.loc[col]; entries.append(f'{v.wins}/{v.cells}, {v.mean_pp:+.2f}')
            else:
                entries.append('Pending')
        table.append('| '+names[bank]+' | '+{'sym':'Symmetric 20–50%','asym':'Asymmetric 20–50%',
                     'cifar100n':'CIFAR-100N human','clean':'Clean'}[regime]+' | '+' | '.join(entries)+' |')
    (ROOT/'RESULTS.md').write_text('# Peer-supported class prototypes\n\nAll acquisitions are unmodified MaxHerding. The primary head uses local covariance. Counts give strict wins / paired checkpoints and mean accuracy gain in percentage points. '+
        'The four budgets are 100, 400, 800 and 1,400. Both versions of Liang and the global-head ablation are in the paired file.\n\n'+
        '\n'.join(table)+'\n\nFor CIFAR and ImageNet the registered panel contains native methods, frozen graph classifiers and Correct & Smooth. For STL the registered panel comes from its separate source-mass study. They are compared separately.\n\n[Method and controls](PROTOCOL.md) · [Every measured pair](paired.csv)\n')
    print(len(paired),'paired comparisons')


if __name__ == '__main__':
    report()
