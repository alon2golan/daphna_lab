"""Audit local orders and join independently collected native MLP scores by exact membership."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent/'selection_pilot_20261212'))
from bank import membership, metadata
ID = ['bank','condition','method','budget','seed','annotation_sha256','membership_key']
PAIR = ['bank','condition','budget','seed','annotation_sha256']


def remote(folder):
    parts = [pd.read_csv(f) for f in sorted(ROOT.glob(f'*/{folder}/*.csv')) if f.stat().st_size]
    if not parts:
        return None
    data = pd.concat(parts, ignore_index=True)
    assert not data.duplicated(ID[:4]).any() and data.seed.eq(0).all()
    assert data.budget.isin(range(100,2001,100)).all()
    return data


def collect():
    parts = []
    for f in sorted(ROOT.glob('*/orders/*/*.csv')):
        data = pd.read_csv(f)
        b, c, m = f.parts[-4], f.parts[-2], f.stem
        assert data.bank.eq(b).all() and data.condition.eq(c).all() and data.method.eq(m).all()
        assert data.seed.eq(0).all() and data.annotation_sha256.eq(metadata(b)['annotations'][c][1]).all()
        assert data.budget.tolist() == list(range(100,2001,100))
        with np.load(f.with_suffix('.npz')) as h:
            rows, known = h['rows'], h['known']
        assert len(rows)==len(np.unique(rows))==2000
        assert all(r.membership_key==membership(rows[:r.budget],known[:r.budget]) for r in data.itertuples())
        parts.append(data)
    all_nn = pd.concat(parts, ignore_index=True)
    assert not all_nn.duplicated(ID[:4]).any()
    assert all_nn.one_nn.between(0,100).all()
    baseline = pd.read_csv(ROOT/'archive_native.csv')
    pilots = []
    ncontrol = 0
    for prefix, unit, ref in [('pc_', 'unit', 'probcover'), ('mh_', 'mh_unit', 'maxherding')]:
        parent = baseline[baseline.method.eq(ref)]
        controls = all_nn[all_nn.method.eq(unit)]
        control = controls.merge(parent,on=PAIR,validate='one_to_one')
        assert len(control)==len(controls)
        assert control.membership_key_x.eq(control.membership_key_y).all()
        np.testing.assert_allclose(control.one_nn_x,control.one_nn_y,atol=.041)
        ncontrol += len(control)
        part = all_nn[all_nn.method.str.startswith(prefix) & all_nn.method.ne(unit)].copy()
        if not len(part):
            continue
        part.loc[part.budget.eq(100),'mlp'] = part[part.budget.eq(100)].merge(
            parent,on=PAIR+['membership_key'],validate='many_to_one')['mlp'].to_numpy()
        pilots.append(part)
    pilot = pd.concat(pilots,ignore_index=True)
    assert len(pilot)+ncontrol == len(all_nn)
    native, nn = remote('native'), remote('nearest')
    if native is not None:
        scored = native.merge(nn, on=ID, validate='one_to_one')
        assert len(scored)==len(native) and scored.mlp.between(0,100).all()
        new = scored[scored.method.eq('released_uherding')]
        previous = baseline[baseline.method.eq('released_uherding')]
        common = previous.merge(new, on=ID,validate='one_to_one')
        np.testing.assert_allclose(common.mlp_x,common.mlp_y,atol=.00001)
        np.testing.assert_allclose(common.one_nn_x,common.one_nn_y,atol=.041)
        extra = new.merge(previous[ID],on=ID,how='left',indicator=True).query('_merge=="left_only"')
        if len(extra):
            extra[ID+['mlp','one_nn']].to_csv(ROOT/'released.csv',index=False)
        cand = scored[scored.method.ne('released_uherding')]
        check = pilot.merge(cand,on=ID,validate='one_to_one')
        assert len(check)==len(cand)
        np.testing.assert_allclose(check.one_nn_x,check.one_nn_y,atol=.041)
        pilot = pilot.set_index(ID)
        pilot.update(cand.set_index(ID)[['mlp']])
        pilot = pilot.reset_index()
    # Never draw a one-point neural curve from the shared cold start.
    pilot.loc[pilot.groupby(['bank','condition','method']).mlp.transform('count')<2,'mlp']=np.nan
    pilot[ID+['changed','one_nn','mlp','val_nn']].to_csv(ROOT/'accuracy.csv',index=False,float_format='%.7f')
    print('audited', len(pilot), 'new budgets,',pilot.mlp.count(),'MLP scores,',ncontrol,'replayed controls')

    cpu = remote('cpu')
    if cpu is not None:
        verified = cpu.merge(all_nn[ID],on=ID,validate='one_to_one')
        assert len(verified)==len(cpu) and verified.cpu_mlp.between(0,100).all()
        common = verified[verified.method.ne('unit')].merge(
            verified[verified.method.eq('unit')][PAIR+['cpu_mlp']].rename(columns={'cpu_mlp':'baseline'}),
            on=PAIR,validate='many_to_one')
        common['gain'] = (common.cpu_mlp-common.baseline).round(5)
        common.to_csv(ROOT/'cpu_pairs.csv',index=False,float_format='%.5f')
    return pilot


if __name__ == '__main__':
    collect()
