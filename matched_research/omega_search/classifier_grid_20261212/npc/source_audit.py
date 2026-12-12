"""Recheck all retained CIFAR scores, architecture paths and the missing ImageNet50 fit."""
import csv
from pathlib import Path
from npc_data import P,ROOT,BANKS,OFFICIAL,read,save,sha


def main():
    src=P/'cifar100_herding_20261119/source/deep_al/vast_noisy/submission20261019'
    files={src/'training.py':'ba78150e85fef7a2f6aee8fb1346417328d9af60aad1678a3fd42ca5499a11e0',
           src/'reference/src/model.py':'f984929a96b7f5f277347e174fc93213c76407eed09cbdb3f3845b1bf2b0d9fb',
           src/'reference/src/data.py':'2388b4050bab7d2efbfc221bda07eedf41d3a2c71ac846811cd91b4cd757d407',
           src/'membership.py':'5350aef66f211b4a713de3365d5c3f7f86876f4677a61c9ee8fcd765df2076e2',
           OFFICIAL/'pycls/core/builders.py':'8ab6b6e1e017747bc1531d5c966f7f4e8187940415c8f6c5ef9b207b3f2399da',
           OFFICIAL/'tools/train_al.py':'feb97fcf09b88bac47bfc3d6ec2b3422c7e16017db83248000f4ed2dea016685'}
    assert all(sha(f)==h for f,h in files.items())
    audit={'code_sha256':{str(f.relative_to(P)):h for f,h in files.items()}}
    for b in BANKS:
        meta=read(ROOT/b/'manifest.json')
        folder=Path(meta['view']).parent
        if b=='imagenet50':
            log=folder/'asym50/npc/official/stdout.log'
            end=log.read_text().split('ProbCover | budget : 1600, noise metrics:')[-1]
            assert 'Predicted noise - 1.000' in end and 'New Labeled Set: 1600' in end
            assert not (folder/'asym50/npc/fits/01600/baseline_result.json').exists()
            audit[b]={'asym50_last_valid':1500,'asym50_1600_predicted_noise_fraction':1.0,
                      'released_log_sha256':sha(log)}
            continue
        diffs=[]
        with (ROOT/b/'readouts.csv').open() as stream:
            for r in csv.DictReader(stream):
                c=r['condition']
                n=int(r['budget'])
                f=folder/'runs'/c/'npc/fits'/f'{n:05d}'/'paired_metrics.json'
                old=read(f)
                assert old['method']=='npc' and old['condition']==c and old['budget']==n and old['seed']==0
                assert old['eligible_sha256']==meta['eligible'] and old['annotation_sha256']==r['annotation_sha256']
                assert old['kept']==int(r['fitted_count']) and old['test_count']==int(r['test_count'])
                assert abs(old['released_linear']-float(r['npc_linear']))<1e-7
                diffs.append(round(abs(old['one_nn_kept']-float(r['one_nn'])),8))
        assert len(diffs)==200
        audit[b]=dict(archived_linear_exact=len(diffs),archived_one_nn_exact=diffs.count(0),one_nn_max_delta_pp=max(diffs))
    save(ROOT/'source_audit.json',audit)
    print(audit)


if __name__=='__main__':
    main()
