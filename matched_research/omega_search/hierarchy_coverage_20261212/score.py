"""Reuse the verified stock Phoenix native evaluator and full-vector label alignment."""
import argparse
import csv
import importlib.util
import json
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
PREVIOUS=HERE.parent/'graph_variance_weight_20261211'
spec=importlib.util.spec_from_file_location('sealed_evaluator',PREVIOUS/'evaluate.py')
ev=importlib.util.module_from_spec(spec);spec.loader.exec_module(ev)
ev.ROOT=HERE
CASES=ev.CASES


def setup(bank,parent):
    root=HERE/bank
    manifest=root/'evaluation_manifest.json'
    if not manifest.exists():
        try: manifest.symlink_to(PREVIOUS/bank/'evaluation_manifest.json')
        except FileExistsError: pass
    assert manifest.resolve()==(PREVIOUS/bank/'evaluation_manifest.json').resolve()
    archive=HERE/'archive_native.csv'
    if not archive.exists():
        try: archive.symlink_to(PREVIOUS/'archive_native.csv')
        except FileExistsError: pass
    assert archive.resolve()==(PREVIOUS/'archive_native.csv').resolve()
    ev.METHODS=(parent,'multi_'+parent,'single_'+parent)
    write=ev.write_csv
    def writer(path,rows):
        if path.name=='candidate_nn.csv': path=path.with_name('candidate_nn_'+parent+'.csv')
        return write(path,rows)
    ev.write_csv=writer
    ev.setup(bank,True)
    with (root/('candidate_nn_'+parent+'.csv')).open() as f:
        recorded={(r['condition'],int(r['budget'])):r for r in csv.DictReader(f) if r['method']==parent}
    with (PREVIOUS/bank/'reference_nn.csv').open() as f:
        ref={(r['condition'],int(r['budget'])):r for r in csv.DictReader(f) if r['method']==parent}
    assert set(recorded)==set(ref)
    for key,row in recorded.items():
        old=ref[key]
        for field in ('bank','method','condition','seed','annotation_sha256','membership_key','test_count'):
            assert row[field]==old[field]
        np.testing.assert_allclose(float(row['one_nn']),float(old['one_nn']),atol=1e-6,rtol=0)
    (root/('setup_'+parent+'.json')).write_text(json.dumps(dict(parent=parent,one_nn_replays=len(ref),
        original_evaluator_sha256=ev.t.sha(PREVIOUS/'evaluate.py'),
        original_manifest_sha256=ev.t.sha(manifest),original_reference_nn_sha256=ev.t.sha(PREVIOUS/bank/'reference_nn.csv'),
        annotations=json.loads(manifest.read_text())['annotations']),indent=2)+'\n')


def fit(bank,parent,index):
    actual=ev.cases(bank)
    condition=actual[index//2];mode=('multi','single')[index%2]
    ev.METHODS=('multi_'+parent,'single_'+parent)
    ev.fit(bank,mode+'_'+parent,condition,'full' if condition=='clean' else 'screen')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage');p.add_argument('bank');p.add_argument('parent');p.add_argument('index',default=0,type=int,nargs='?')
    args=p.parse_args()
    if args.stage=='setup': setup(args.bank,args.parent)
    else: fit(args.bank,args.parent,args.index)
