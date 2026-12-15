import csv
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
from intervention import install

ROOT=Path(__file__).resolve().parent
P=ROOT.parent

sys.path.insert(0,str(P/'prototype_transfer_20261211'))
import transfer as t
assert t.sha(Path(t.__file__))=='92ee881a1aa1f05554a4666ca63fcf0e63b681bb392d6c1a38837b6adbd5dde7'

CASES=('clean','sym20','sym30','sym40','sym50','asym20','asym30','asym40','asym50','cifar100n')
BUDGETS=tuple(range(100,1401,100))


def module(path,pin):
    assert t.sha(path)==pin
    spec=importlib.util.spec_from_file_location('frozen_npc_adapter',path)
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    return mod


def binding(backend, mode, traces, radius):
    original=backend.official_cli
    def cli(official,argv):
        argv=list(argv)
        argv[argv.index('--num_episodes')+1]='14'
        for flag,val in (('--al','npc'),('--lnl','aum'),('--max_epoch','500'),('--delta_policy','constant'),('--initial_delta','0.65')):
            assert argv[argv.index(flag)+1]==val,(flag,argv)
        record=traces.with_name(traces.stem+'-cli.json')
        argv[argv.index('--initial_delta')+1]=str(radius)
        record.write_text(json.dumps(argv,indent=2)+'\n')
        install(mode,traces,radius)
        return original(official,argv)
    backend.official_cli=cli


def run(bank,case,mode,radius):
    t.CASES=CASES
    cases=CASES[:-1] if bank=='imagenet50' else CASES
    assert case in cases and mode in ('unit','discount')
    assert radius==.65 or (bank=='imagenet50' and radius==.85)
    history,source,view,eligible,ann,observed,truth=t.archive(bank)
    folder=ROOT/('r%02d'%round(radius*100))/bank
    target=folder/mode;trace_dir=target/'trace';trace_dir.mkdir(parents=True,exist_ok=True)
    trace=trace_dir/(case+'.json')
    if bank=='imagenet50':
        ref=module(source/'npc.py','f95cb027ee4b3eaecf310a9c30828d5208a58115e280af9e3ee7f474cb48bd7e')
        assert ref.VIEW.resolve()==view.resolve()
        ref.ROOT,ref.TASKS,ref.BUDGETS=target,[(case,'npc')],BUDGETS
        binding(ref.ref,mode,trace,radius)
        own=target/'npc_reference'/case/'npc'
        if not (own/'summary.json').is_file():ref.run(0)
    else:
        ref=module(P/'cifar100_published_controls_45k_20261129/code/run.py','d247450bda885e06bdf69096110292878fea0085d49ce3aaf8ce362869a9c40e')
        ref.verify(Path(ref.npc.__file__),ref.WRAPPER_SHA)
        link=target/'inputs'
        try:link.symlink_to(view,target_is_directory=True)
        except FileExistsError:pass
        assert link.resolve()==view.resolve()
        ref.WORK,ref.TASKS=target,[(case,'npc')]
        ref.npc.BANK_HASHES=t.read(view/'inputs.json')['original_sha256']
        original=ref.npc.run
        def bounded(args):
            ref.npc.BUDGETS=BUDGETS
            return original(args)
        ref.npc.run=bounded
        binding(ref.npc,mode,trace,radius)
        ref.run(0)
        own=target/'runs'/case/'npc'
    if mode=='discount':
        logs=t.read(trace)
        assert sum(r['share'] for r in logs)==1400
        assert all(r['reweighted']==0 for r in logs if r['start']<100)
    ux=t.original(False)
    test=ux['unit'](np.load(view/'test_features.npy',mmap_mode='r'))
    train=ux['unit'](np.load(view/'train_features.npy',mmap_mode='r'))
    records=[];last=np.empty(0,dtype=int)
    for b in BUDGETS:
        fit=own/'fits'/f'{b:05d}'
        with np.load(fit/'fit_inputs.npz') as h:ids,y,keep=h['acquired_indices'],h['observed_labels'],h['base_keep']
        assert len(ids)==len(np.unique(ids))==b and keep.dtype==bool and keep.any()
        np.testing.assert_array_equal(last,ids[:-100]);last=ids.copy()
        np.testing.assert_array_equal(y,observed[case][ids])
        result=t.read(fit/'baseline_result.json')
        assert result['budget']==b and result['kept']==keep.sum() and result['fit_inputs_sha256']==t.sha(fit/'fit_inputs.npz')
        official=history/case/'npc'/'fits'/f'{b:05d}'/'fit_inputs.npz'
        if not official.is_file() and bank!='imagenet50':raise ValueError(f'Archived fit missing {official}')
        matched_order=matched_mask=None
        if official.is_file():
            with np.load(official) as h:
                matched_order=np.array_equal(h['acquired_indices'],ids)
                matched_mask=bool(matched_order and np.array_equal(h['base_keep'],keep))
        nn=100*np.mean(ux['classify'](test,train[ids[keep]],y[keep])==truth)
        records.append(dict(bank=bank,condition=case,budget=b,seed=0,annotation_sha256=ann[case][1],test_count=len(truth),
            radius=radius,method=mode,npc_linear=result['accuracy'],
            selected_hash=hashlib.sha256(np.asarray(ids,dtype='<i8').tobytes()).hexdigest(),
            mask_hash=hashlib.sha256(keep.tobytes()).hexdigest(),one_nn=nn,kept=int(keep.sum()),fit_sha256=result['fit_inputs_sha256'],
            matches_original_order=matched_order,matches_original_mask=matched_mask))
    out=target/'scores';out.mkdir(exist_ok=True)
    path=out/(case+'.csv');temp=path.with_suffix('.pending')
    with temp.open('w',newline='') as stream:
        w=csv.DictWriter(stream,fieldnames=list(records[0]),lineterminator='\n');w.writeheader();w.writerows(records)
    temp.replace(path)


if __name__=='__main__':
    run(*sys.argv[1:4],float(sys.argv[4]))
