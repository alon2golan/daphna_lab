"""Run only missing clean MLP budgets. Keep the original STL experiment read-only."""
import hashlib
from pathlib import Path
import sys

OUT = Path(__file__).resolve().parent
SOURCE = OUT.parent/'prototype_stl10_20261211'
for name,expected in [('score','db6886ed715b262b84c3c693abbcea5af4e2cb0e6c65a68cc44d24a675ac5bb0'),
                      ('study','e06945e9d29d89d68e2292d9a02336d8715719bc476f1c324903bd9816c66281')]:
    assert hashlib.sha256((SOURCE/(name+'.py')).read_bytes()).hexdigest()==expected
sys.path.insert(0,str(SOURCE))
import score

index=int(sys.argv[1])
assert score.CASES[0]=='clean'
assert index in (0,1,2,4) and score.METHODS[index] in ('maxherding','probcover','pc_calibrated','uherding')
score.ROOT=OUT
# Only 'expand' consults the exploratory promotion list. Every non-screen stage
# asks the same evaluator to fit B minus FIRST, and uses original order files.
assert set(score.budgets('fill'))==set(range(100,1401,100))-{100,400,800,1400}
score.readout(index,'fill')
