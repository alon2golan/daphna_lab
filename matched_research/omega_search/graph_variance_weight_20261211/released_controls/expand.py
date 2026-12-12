"""Extend each finished adaptive U order from four native checkpoints to all fourteen."""
import argparse
import csv
import json
from pathlib import Path
import shutil

from control import ASYM,BUDGETS,HEAD,METHOD,ROOT,bindings,digest,write_csv

FULL=ROOT/'full_native'


def link(dst,src):
    if not dst.exists():
        try: dst.symlink_to(src,target_is_directory=src.is_dir())
        except FileExistsError: pass
    assert dst.resolve()==src.resolve()


def run(bank,index):
    controls,_,_=bindings()
    case=ASYM[index]
    old=ROOT/bank
    new=FULL/bank
    new.mkdir(parents=True,exist_ok=True)
    link(FULL/'reuse.csv',ROOT/'reuse.csv');link(new/'orders',old/'orders')
    order=old/'orders'/case/(METHOD+'.npz')
    audit=json.loads((ROOT/'exports'/bank/(case+'.json')).read_text())
    assert digest(order)==audit['order_sha256'] and len(audit['history_sha256'])==14
    original=old/'output'/f'{case}_{METHOD}.csv'
    target=new/'output'/original.name
    original_hash=digest(original)
    previous={int(row['budget']):row for row in csv.DictReader(original.open())}
    assert set(previous)==set(HEAD)
    target.parent.mkdir(exist_ok=True)
    if not target.exists(): shutil.copy2(original,target)
    controls.ROOT=FULL
    controls.fit(bank,case,METHOD)
    heads={int(row['budget']):row for row in csv.DictReader(target.open())}
    assert len(heads)==14 and set(heads)==set(BUDGETS)
    for b,oldscore in previous.items():
        for k in ('membership_key','annotation_sha256','mlp','provenance'): assert heads[b][k]==oldscore[k]
    prior=ROOT/'exports'/bank/(case+'.csv')
    rows=list(csv.DictReader(prior.open()))
    assert len(rows)==14 and digest(order)==audit['order_sha256'] and digest(original)==original_hash
    for row in rows:
        b=int(row['budget']);fit=heads[b]
        assert fit['bank']==bank and fit['condition']==case and fit['method']==METHOD and int(fit['seed'])==0
        assert fit['annotation_sha256']==row['annotation_sha256'] and fit['membership_key']==row['membership_key']
        if b in HEAD: assert abs(float(row['mlp'])-float(fit['mlp']))<1e-10
        else: assert not row['mlp']
        row['mlp']=fit['mlp'];row['native_provenance']=fit['provenance']
    path=ROOT/'full_exports'/bank/(case+'.csv')
    write_csv(path,rows)
    path.with_suffix('.json').write_text(json.dumps(dict(order_sha256=audit['order_sha256'],original_14_readouts_sha256=digest(prior),
        original_four_native_sha256=original_hash,filled_native_sha256=digest(target),reused_native=list(HEAD),
        added_native=[b for b in BUDGETS if b not in HEAD]),indent=2)+'\n')
    print(bank,case,'ten added native checkpoints; previous four and all 14 raw 1NN cells verified')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('bank',choices=('simclr','imagenet50'))
    parser.add_argument('index',type=int,choices=range(4));args=parser.parse_args();run(args.bank,args.index)
