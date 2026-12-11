"""Use the completed U worker's two CPU threads for the final four asymmetric fits."""
from pathlib import Path
import native

if __name__=="__main__":
    # The main worker proceeds in ascending rate. It reads these completed per-fit
    # JSONs, then merges them once. Avoid contending for its aggregate CSV.
    native.CASES=[("asym50",932),("asym50",931),("asym40",932),("asym40",931)]
    native.save=lambda *args:None
    native.evaluate_all()
