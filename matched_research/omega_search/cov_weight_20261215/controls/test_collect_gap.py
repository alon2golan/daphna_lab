"""Only compare matched, complete draws in the follow-up."""
import pandas as pd
import collect_gap as c

rows=pd.concat([pd.read_csv(c.STUDY/f'gap_draws_{b}.csv') for b in ['byol','simclr','imagenet50']])
rows=rows[rows.budget.le(1400)&rows.method.eq('fine_pc')]
test=pd.concat([rows.assign(method=m) for m in c.METHODS])
assert len(c.join(test))==56
assert c.join(test[test.method.eq('uherding')]).empty
partial=c.join(test[test.draw.ne(2026121601)])
assert len(partial)==8 and partial.condition.eq('cifar100n').all()
for invalid in (test.assign(annotation_sha256='misaligned'),pd.concat([test,test])):
    try:c.join(invalid)
    except ValueError:continue
    raise AssertionError('Accepted invalid control scores')
print('Checked paired controls on three new draws, fixed human labels, partial scores and incorrect digests.')
