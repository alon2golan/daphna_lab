"""Reject missing, duplicated, mismatched or unpublished study cells."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent
EXPECTED={('fresh','maxherding'):140,('fresh','probcover'):140,('simclr','maxherding'):140,
          ('imagenet50','maxherding'):126,('stl21','maxherding'):126,('stl22','maxherding'):112}
KEY=['bank','selector','condition','draw','seed','budget','annotation_sha256','membership_key','test_count']


def main():
    reports=[]
    for (bank,selector),count in EXPECTED.items():
        folder=ROOT/bank/selector
        raw=pd.read_csv(folder/'accuracy.csv');split=pd.read_csv(ROOT/'class_balance'/bank/selector/'accuracy.csv')
        mix=json.loads((folder/'mixing.json').read_text());audit=json.loads((folder/'author_replay.json').read_text())
        assert len(mix['finished'])==len(raw)==len(split)==count and not mix['unavailable']
        assert not raw.duplicated(KEY).any() and not split.duplicated(KEY).any()
        assert set(raw.budget)==set(range(100,1401,100)) and raw.release_protocol.eq('historical_centered_start').all()
        assert set(zip(raw.budget,raw.condition))=={(r['budget'],r['condition']) for r in mix['finished']}
        check=raw.merge(split,on=KEY,suffixes=('_parent','_ablation'),validate='one_to_one');assert len(check)==count
        for head in ('unit','mass'):np.testing.assert_allclose(check[head+'_parent'],check[head+'_ablation'],atol=1e-10,rtol=0)
        assert audit['distinct_predictions']<=1 and audit['relative_max_score_error']<1e-4 and audit['degree_gauge_residual']<1e-7
        if bank.startswith('stl'):
            controls=pd.read_csv(ROOT/bank/'controls.csv');assert len(controls)==count
            assert len(raw.merge(controls,on=['budget','condition','draw','membership_key','annotation_sha256','test_count'],validate='one_to_one'))==count
        reports.append(dict(bank=bank,selector=selector,paired_checkpoints=count,author_prediction_discrepancies=audit['distinct_predictions'],author_evaluated=audit['test_images']))
    byol=json.loads((ROOT/'byol/maxherding/mixing.json').read_text());assert len(byol['unavailable'])==140 and not byol['finished']
    data=pd.read_csv(ROOT/'accuracy.csv');assert len(data)==sum(EXPECTED.values());both=pd.read_csv(ROOT/'class_balance/paired.csv')
    strong=both[both.candidate.eq('within')&both.reference.eq('all_registered')&both.budget.isin([100,400,800,1400])]
    assert len(strong)==184
    cert=dict(verified_primary_rows=len(data),verified_decomposition_rows=sum(EXPECTED.values()),four_budget_full_panel_rows=len(strong),byol_unavailable=140,verified_banks=reports)
    (ROOT/'verification.json').write_text(json.dumps(cert,indent=2)+'\n');print(cert,flush=True)


if __name__=='__main__':main()
