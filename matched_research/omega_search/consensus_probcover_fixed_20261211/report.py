"""Pair fixed-radius scores with the four frozen references and two NPC comparisons."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from fixed import ARM, CASES, ROOT

KEY = ['condition','budget','seed','annotation_sha256']
CORE = ['probcover','pc_calibrated','maxherding','uherding']
EXTRA = ['npc','weighted_npc']


def compare(bank,head):
    root = ROOT/bank
    file = root/('nearest.csv' if head == 'one_nn' else 'accuracy.csv')
    if not file.is_file():
        return []
    data = pd.read_csv(file)
    assert set(data.bank) == {bank} and (data.test_count == 10000).all()
    arm = data[data.method.eq(ARM)].set_index(KEY)[head]
    clean_ref = pd.read_csv(ROOT.parent/'balanced_coverage_20261211/pilot_accuracy.csv')
    clean_ref = clean_ref[clean_ref.bank.eq(bank) & clean_ref.method.eq('pc_calibrated')]
    if head == 'one_nn':
        grid, cases = list(range(100,1401,100)), list(CASES)
        calibrated = data[data.method.eq('pc_calibrated')]
        replay = calibrated.set_index(KEY)[head]
        native = clean_ref.set_index(KEY)[head]
        overlap = replay.index.intersection(native.index)
        assert len(overlap) == len(CASES)*4
        np.testing.assert_allclose(replay.loc[overlap],native.loc[overlap],atol=.0100001,rtol=0)
    else:
        grid = [100,400,800,1400]
        cases = json.loads((root/'gate.json').read_text())['native_conditions']
        calibrated = clean_ref
    assert arm.index.is_unique and set(arm.index.get_level_values('seed')) == {0}
    assert {(c,b) for c,b,*_ in arm.index} == {(c,b) for c in cases for b in grid}
    prior = pd.read_csv(ROOT.parent/f'adaptive_coverage/split_20261208/exports/{bank}/accuracy.csv')
    control = pd.concat([prior[prior.method.isin(['probcover','maxherding','uherding',*EXTRA])],calibrated])
    table = control.pivot(index=KEY,columns='method',values=head).loc[arm.index, CORE+EXTRA]
    assert table.notna().all().all()
    sets = {name:[name] for name in CORE+EXTRA}
    sets.update(best_four=CORE, best_with_npc=CORE+EXTRA)
    rows = []
    for ref,names in sets.items():
        comparison = table[names]
        best = comparison.max(axis=1)
        rows.append(pd.DataFrame(dict(candidate_accuracy=arm,reference_accuracy=best,
            winning_reference=comparison.idxmax(axis=1),delta_pp=(arm-best).round(6))).reset_index().assign(
                bank=bank,head=head,reference=ref))
    return rows


def report():
    pairs = pd.concat([block for bank in ('byol','simclr') for head in ('one_nn','mlp') for block in compare(bank,head)],ignore_index=True)
    pairs.to_csv(ROOT/'paired.csv',index=False,float_format='%.6f')
    stats = pairs.groupby(['bank','head','reference','condition']).delta_pp.agg(budgets='size',
        wins=lambda x:x.gt(0).sum(),ties=lambda x:x.eq(0).sum(),mean_pp='mean').reset_index()
    stats['passed'] = stats.wins.ge(stats['head'].map(dict(one_nn=12,mlp=3))) & stats.mean_pp.round(6).ge(.50)
    stats.to_csv(ROOT/'summary.csv',index=False,float_format='%.6f')
    first = stats[stats['head'].eq('one_nn') & stats.reference.eq('best_four')]
    for bank,scores in first.groupby('bank'):
        passed = set(scores.loc[scores.passed,'condition'])
        assert set(scores.condition) == set(CASES)
        gate = dict(bank=bank,native_conditions=[c for c in CASES if c in passed],criterion='12/14 strict wins and mean >= 0.50 pp vs best of four')
        path = ROOT/bank/'gate.json'
        if path.exists() and json.loads(path.read_text()) != gate:
            raise ValueError('Gate changed after initial export')
        path.write_text(json.dumps(gate,indent=2)+'\n')


if __name__ == '__main__':
    report()
