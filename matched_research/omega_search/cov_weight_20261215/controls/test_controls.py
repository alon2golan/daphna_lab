"""Exercise joins with synthetic control fixtures, never publishing them."""
import importlib.util
from pathlib import Path

import pandas as pd

folder = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('control_collector',folder/'collect.py')
c = importlib.util.module_from_spec(spec)
spec.loader.exec_module(c)
d = pd.read_csv(c.OUT/'locked_scores.csv', dtype={'draw':str})
base = d[d.budget.le(1400)&d.method.eq('probcover')]
human = pd.concat([base[base.condition.eq('cifar100n')].assign(method=m) for m in c.METHODS])
result = c.join(d,human)
assert len(result) == 10 and result.condition.eq('cifar100n').all()
assert c.join(d,human[human.method.eq('uherding')]).empty
# A synthetic join fixture exercises the five-draw requirement only.
keys = d[d.budget.le(1400)&d.condition.str.startswith('sym')&d.method.eq('probcover')]
panel = pd.concat([keys.assign(method=m) for m in c.METHODS])
paired = c.join(d,panel)
expected = pd.read_csv(c.OUT/'locked.csv').query('cap==1400 and reference=="best2"')
assert len(paired)==60
assert paired[paired.reference.eq('with_published')].wins.sum()==expected[expected.condition.str.startswith('sym')].wins.sum()==151
assert len(c.join(d,panel.iloc[1:]))==55
for wrong in [human.assign(annotation_sha256='bad'),pd.concat([human,human])]:
    try:
        c.join(d,wrong)
    except ValueError:
        continue
    raise AssertionError('Invalid join')
print('Checked fixed human controls, five-draw pairing and incomplete acquisitions.')
