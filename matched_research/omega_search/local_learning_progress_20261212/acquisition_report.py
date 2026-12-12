from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"directional_label_weight_20261212"))
from report import report

if __name__=="__main__":
    report(HERE,{"progress_pc":["permuted_progress_pc"]},"acquisition_pairs.csv")
