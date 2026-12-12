"""Refresh and audit this local study as all ten original-parameter trajectories complete."""
import time
from pathlib import Path
import pandas as pd
import report

r=Path(__file__).resolve().parent
while True:
    report.main()
    if (r/'accuracy.csv').exists():
        t=pd.read_csv(r/'accuracy.csv').metric.value_counts()
        if t.get('mlp',0)==160 and t.get('one_nn',0)==560:break
    time.sleep(55)
