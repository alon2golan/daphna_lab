"""Generate the immutable pre-extension pairing table for the propagation worker."""
from pathlib import Path
import csv,sys
import pandas as pd
HERE=Path(__file__).resolve().parent
UI=HERE.parents[3]/"vast_herding_dashboard_20261120"
sys.path.insert(0,str(UI.parent))
from vast_herding_dashboard_20261120.classifier_comparison import measurements, random_scores
def export():
    data=measurements()
    rand=random_scores(data[(data.bank=='byol') & (data.condition=='clean')])
    data=pd.concat([data,rand],ignore_index=True)
    cols=['bank','condition','method','budget','membership_key','annotation_sha256','fitted_count','test_count','seed','draw']
    early=data.loc[data.budget<=2000,cols].sort_values(cols[:4])
    assert len(early)==2335 and not early.duplicated(cols[:4]).any()
    early.to_csv(HERE/'roster.csv',index=False)
if __name__=='__main__':export()
