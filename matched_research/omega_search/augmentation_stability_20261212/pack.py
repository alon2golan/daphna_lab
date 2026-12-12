"""Pin the same canonical features, complete annotation vectors and ordinary baseline orders."""
import json
from pathlib import Path
import numpy as np
from features import CACHE,CIF,LAB,ROOT,SMALL,STL,digest


def main(bank):
    out=CACHE/'shared'/bank;out.mkdir(exist_ok=True,parents=True);orders=out/'base_orders';orders.mkdir(exist_ok=True)
    def link(path,to):
        if not to.exists():to.symlink_to(path.resolve())
        assert to.resolve()==path.resolve()
    if bank=='cifar':
        meta=json.loads((LAB/'graph_variance_weight_20261211/portable_full/manifest.json').read_text());eligible=np.load(CIF/'eligible_rows.npy');clean=np.load(CIF/'train_targets.npy')
        whole=np.load(SMALL/'human/clean.npy');np.testing.assert_array_equal(clean,whole);human=SMALL/'human/human.npy';assert digest(human)==meta['labels']['cifar100n_0']
        for name,file in [('canonical','eligible'),('test','test'),('truth','test_targets'),('eligible','eligible_rows'),('full_clean','train_targets'),('validation','validation'),('validation_rows','validation_rows')]:
            source=CIF/(file+'.npy');link(source,out/(name+'.npy'))
            if file in meta['files']:assert digest(source)==meta['files'][file]
        link(SMALL/'human/clean.npy',out/'official_clean.npy');link(human,out/'official_human.npy')
        names=list(meta['labels']); source_order=CIF/'orders'
        for name in names:
            sp=CIF/('observed_'+name+'.npy');assert digest(sp)==meta['labels'][name];link(sp,out/(name+'.npy'))
    else:
        meta=json.loads((STL/'manifest.json').read_text());clean=np.load(STL/'train_targets.npy');eligible=np.arange(len(clean));np.save(out/'eligible.npy',eligible)
        for name,file in [('canonical','train_features'),('test','test_features'),('truth','test_targets'),('full_clean','train_targets')]:
            source=STL/(file+'.npy');assert digest(source)==meta['files'][file];link(source,out/(name+'.npy'))
        link(STL/'train_targets.npy',out/'clean_-1.npy');names=['clean_-1'];source_order=STL.parent/'orders'
        successor=np.zeros(10,dtype=int)
        for group in [(0,8,9,2),(1,7),(3,5),(4,6)]:successor[list(group)]=np.roll(group,-1)
        assert np.all(successor!=np.arange(10))
        for draw in (21,22):
            idx=np.random.default_rng(np.random.SeedSequence([draw,1])).permutation(len(clean))
            for rate in (20,30,40,50):
                sym=f'sym{rate}_{draw}';orig=STL/f'sym{rate}_draw{draw}.npy';assert digest(orig)==meta['files'][orig.stem];link(orig,out/(sym+'.npy'));names.append(sym)
                asym=f'asym{rate}_{draw}';observed=clean.copy();take=idx[:len(idx)*rate//100];observed[take]=successor[clean[take]];assert (observed!=clean).sum()==len(take);np.save(out/(asym+'.npy'),observed);names.append(asym)
    for m in ('maxherding','probcover'):
        link(source_order/(m+'.npy'),orders/(m+'.npy'))
    for name in names:
        case,draw=name.split('_');sfx=name if bank=='cifar' else (case if case=='clean' else f'{case}_draw{draw}')
        source=source_order/('uherding_'+sfx+'.npy')
        if source.is_file():link(source,orders/('uherding_'+name+'.npy'))
    annotations={name:digest(out/(name+'.npy')) for name in names}
    assert len(np.unique(eligible))==len(eligible) and len(clean)==(50000 if bank=='cifar' else 5000)
    cert=dict(bank=bank,eligible=len(eligible),full_rows=len(clean),annotations=annotations,
              inputs={f.name:digest(f) for f in out.glob('*.npy') if f.stem not in names},
              orders={f.name:digest(f) for f in orders.glob('*.npy')})
    p=out/'manifest.json';p.write_text(json.dumps(cert,indent=2)+'\n');(ROOT/bank).mkdir(exist_ok=True);(ROOT/bank/'inputs.json').write_text(p.read_text())
if __name__=='__main__':
    import sys
    main(sys.argv[1])
