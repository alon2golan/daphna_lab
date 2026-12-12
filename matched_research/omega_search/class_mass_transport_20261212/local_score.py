from pathlib import Path
import sys

from mass_projection import ARMS

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'prototype_jackknife_20261212'))
import score

if __name__=='__main__':
    score.ROOT=HERE/'fresh_simclr'
    score.METHODS=ARMS
    score.report=lambda *args:None
    score.run()
