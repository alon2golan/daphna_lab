"""From repo root, export only the identity columns of the five dashboard histories."""
from pathlib import Path
import pandas as pd
from vast_herding_dashboard_20261120 import classifier_comparison as app, classifier_sync

HERE = Path(__file__).resolve().parent

def dashboard():
    active = app.measurements()
    rand = [app.random_scores(group) for _, group in active.groupby(["bank", "condition"])]
    rows = pd.concat([active, *rand], ignore_index=True)[classifier_sync.PAIRS].copy()
    assert not rows.isna().any().any()
    for col in ["budget", "seed", "draw", "test_count", "fitted_count"]:
        assert rows[col].eq(rows[col].astype(int)).all()
        rows[col] = rows[col].astype(int)
    assert not rows.duplicated(classifier_sync.IDENTITY).any()
    return rows.sort_values(classifier_sync.IDENTITY).reset_index(drop=True)

if __name__ == "__main__":
    frame = dashboard()
    print(frame.groupby(["bank", "method"]).size(), len(frame))
    frame.to_csv(HERE/"roster.csv", index=False)
