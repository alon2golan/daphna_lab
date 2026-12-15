"""Sanity checks for comparison bounds, follow-up selection and bank pairing."""
from report import *
p=dict(np.load(UI/'neighbour_extended.npz'))
assert len(p['keys'])==len(set(p['keys']))
assert len(p['all_children'])==182 and len(p['ten'])==10
assert set(p['all_children'])<=set(p['keys'])
assert p['winner'].item()=='fusion0.4_b30'
for r,k,s,pairs,wins in [('clean',S,slice(14),126,96),('sym',S,slice(14),504,448),('human',S,slice(14),84,69),
                         ('clean','fusion0.4_b30',slice(20,None),144,141),
                         ('sym','fusion0.4_b30',slice(20,None),576,538),
                         ('human','fusion0.4_b30',slice(20,None),96,93)]:
    d=score(p,0,r)
    f=result(d[k][...,s],np.maximum(d[L][...,s],d[G][...,s]))
    assert (f['pairs'],f['wins'])==(pairs,wins)
if 'repeats' in p:
    for k,s,ref,n in [(S,slice(14),L,998),('fusion0.4_b30',slice(20,None),G,1059)]:
        ssum=0
        for draw in (1,2):
            d=score(p,draw,'sym')
            ssum+=result(d[k][...,s],d[ref][...,s])['wins']
        assert ssum==n,(k,ssum)
audit=pd.read_csv(ROOT/'audit.csv')
assert audit.max_diff.max()<=2
rep=pd.read_csv(ROOT/'replay_long.csv')
assert len(rep)==162 and (rep.replayed==rep.saved).all()
assert len(list((ROOT/'scores_mix').glob('*/*.npz')))==108
print('All paired checks passed.')
