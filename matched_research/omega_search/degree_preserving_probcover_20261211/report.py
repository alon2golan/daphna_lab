"""Pair the fixed-degree arm to six external controls using the calibrated pilot's joins."""
import importlib.util
import json

import pandas as pd

from degree import ARM, BANKS, CASES, ROOT


def source_report():
    path = ROOT.parent/'consensus_probcover_20261211/report.py'
    spec = importlib.util.spec_from_file_location('calibrated_results',path)
    report = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(report)
    report.ROOT,report.DATA,report.ARM = ROOT,ROOT.parent,ARM
    return report


def native(bank,old):
    f = ROOT/bank/'accuracy.csv'
    if not f.exists(): return []
    cells = pd.read_csv(f)
    cases = json.loads((f.parent/'gate.json').read_text())['native_conditions']
    budget = [100,400,800,1400]
    assert set(cells.method)=={ARM} and set(cells.seed)=={0} and cells.test_count.eq(2500 if bank=='imagenet50' else 10000).all()
    assert set(zip(cells.condition,cells.budget))=={(c,b) for c in cases for b in budget}
    arm = cells.set_index(old.KEY).mlp
    assert arm.index.is_unique
    frozen = pd.read_csv(old.DATA/f'adaptive_coverage/split_20261208/exports/{bank}/accuracy.csv')
    cal = pd.read_csv(old.DATA/'balanced_coverage_20261211/pilot_accuracy.csv')
    refs = old.CORE+old.EXTRA
    data = pd.concat([frozen[frozen.method.isin(refs[1:])],cal[cal.bank.eq(bank)&cal.method.eq(refs[0])]])
    table = data.pivot(index=old.KEY,columns='method',values='mlp').loc[arm.index,refs]
    assert table.notna().all().all()
    groups = {r:[r] for r in refs}; groups.update(best_four=old.CORE,best_with_npc=refs)
    rows=[]
    for ref,names in groups.items():
        choices=table[names]; best=choices.max(axis=1)
        rows.append(pd.DataFrame(dict(candidate_accuracy=arm,reference_accuracy=best,winning_reference=choices.idxmax(axis=1),
            delta_pp=(arm-best).round(6))).reset_index().assign(bank=bank,head='mlp',reference=ref))
    return rows


def run():
    old=source_report()
    records=[]
    for bank in BANKS:
        records.extend(old.compare(bank,'one_nn'))
        records.extend(native(bank,old))
    paired=pd.concat(records,ignore_index=True)
    paired.to_csv(ROOT/'paired.csv',index=False,float_format='%.6f')
    s=paired.groupby(['bank','head','reference','condition']).delta_pp.agg(budgets='size',wins=lambda x:x.gt(0).sum(),
        ties=lambda x:x.eq(0).sum(),mean_pp='mean').reset_index()
    s['passed']=s.wins.ge(s['head'].map(dict(one_nn=12,mlp=3))) & s.mean_pp.round(6).ge(.50)
    s.to_csv(ROOT/'summary.csv',index=False,float_format='%.6f')
    gates=s[s.reference.eq('best_with_npc') & s['head'].eq('one_nn')]
    for bank,cells in gates.groupby('bank'):
        cases=CASES[:-1] if bank=='imagenet50' else CASES
        assert set(cells.condition)==set(cases) and cells.budgets.eq(14).all()
        passed=set(cells.loc[cells.passed,'condition'])
        gate=dict(bank=bank,native_conditions=[c for c in cases if c in passed],criterion='12/14 strict wins and mean >=0.50 pp vs best of six')
        f=ROOT/bank/'gate.json'
        if f.exists() and json.loads(f.read_text())!=gate: raise ValueError('Gate changed')
        f.write_text(json.dumps(gate,indent=2)+'\n')


if __name__=='__main__':run()
