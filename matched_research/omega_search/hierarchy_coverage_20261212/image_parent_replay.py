"""Repeat the original ImageNet50 clean PC head when old per-image predictions are absent."""
import csv
import hashlib
import json
from pathlib import Path
from score import HERE, PREVIOUS, ev

def main():
    bank,parent='imagenet50','probcover'
    work=HERE/'parent_replay'
    bank_dir=work/bank
    orders=bank_dir/'evaluation/orders/clean'
    orders.mkdir(exist_ok=True,parents=True)
    for target,source in [(bank_dir/'evaluation_manifest.json',PREVIOUS/bank/'evaluation_manifest.json'),
                          (orders/(parent+'.npz'),HERE/bank/'evaluation/orders/clean'/(parent+'.npz'))]:
        if not target.exists():target.symlink_to(source)
        assert target.resolve()==source.resolve()
    archive=PREVIOUS/'archive_native.csv'
    with archive.open() as f:
        reader=csv.DictReader(f)
        header=reader.fieldnames
        original={int(r['budget']):r for r in reader if r['bank']==bank and r['method']==parent and r['condition']=='clean'}
    # This isolated evaluator cache starts empty so the original head emits missing predictions.
    empty=work/'archive_native.csv'
    if not empty.exists():
        with empty.open('w',newline='') as f:csv.writer(f).writerow(header)
    with empty.open() as f:assert not list(csv.DictReader(f))
    ev.ROOT=work
    ev.fit(bank,parent,'clean','full')
    with (bank_dir/'native'/('clean_'+parent+'.csv')).open() as f:
        measured={int(r['budget']):r for r in csv.DictReader(f)}
    checks={}
    for b in range(100,1401,100):
        old,new=original[b],measured[b]
        assert old['annotation_sha256']==new['annotation_sha256'] and old['membership_key']==new['membership_key']
        prediction=bank_dir/'evaluation/scores'/(new['membership_key']+'.predictions.npy')
        checks[b]=dict(membership=new['membership_key'],original=float(old['mlp']),replay=float(new['mlp']),
                       exact=abs(float(old['mlp'])-float(new['mlp']))<1e-6,prediction_sha256=ev.t.sha(prediction))
    (HERE/bank/'clean_parent_replay_probcover.json').write_text(json.dumps(checks,indent=2)+'\n')
    import clean_ci
    clean_ci.main(bank,parent)
    print('Parent native accuracy replayed at',sum(r['exact'] for r in checks.values()),'of 14 budgets',flush=True)

if __name__=='__main__':main()
