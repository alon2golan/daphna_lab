"""Verify raw 1NN for every completed full-pool trajectory after the last U batch."""
from pathlib import Path
import shutil
from prepare import DATA, ROOT, CASES
import nearest

if __name__=="__main__":
    folder=DATA/"all_nn";folder.mkdir(exist_ok=True)
    dest=folder/"manifest.json"
    if not dest.exists():dest.symlink_to(ROOT/"manifest.json")
    assert all((DATA/"orders"/f"uherding_{c}_{d}.npy").is_file() for c,d in CASES)
    nearest.DATA=DATA;nearest.ROOT=folder;nearest.CASES=CASES
    nearest.run()
    tmp=ROOT/"nearest.complete.pending";shutil.copyfile(folder/"nearest.csv",tmp);tmp.replace(ROOT/"nearest.csv")
    print("All 840 raw cosine readouts completed")
