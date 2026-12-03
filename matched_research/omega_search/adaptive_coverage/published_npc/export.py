"""Export only verified native metrics; the original collector uses the standard library."""
from pathlib import Path

import collect_heads

if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    collect_heads.HEADS = root
    collect_heads.ACQUISITIONS = root / "acquisitions/runs"
    collect_heads.collect(root / "accuracy.csv")
