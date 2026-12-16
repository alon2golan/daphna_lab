"""Control the strength of a single feature-vote multiplier on the batch discount."""
import sys
from evidence import BANKS,select,lock,Evidence
from direction import mass

RULES=['times','boost','added']

class Blended(Evidence):
    def __call__(self,z,ids,rule):
        u=super().__call__(z,ids,'feature')
        m=mass(z,ids)
        if rule=='times':return u/(1+m)
        if rule=='boost':return (1+u)/(1+m)
        if rule=='added':return u/(1+m*u)
        raise ValueError(rule)

def report():
    import pandas as pd
    from evidence import HERE
    from evidence_valid import rank
    data=pd.concat([pd.read_csv(HERE/f'evidence_blend_valid_{b}.csv') for b in BANKS])
    assert len(data)==490
    print('Shortlist',rank(data,RULES)[0])
if __name__=='__main__':
    for b in sys.argv[1:]:
        if b=='lock':lock('blend',BANKS,RULES)
        elif b=='report':report()
        elif b.startswith('valid_'):
            from evidence_valid import check
            check(b[6:],'blend',RULES)
        else:select(b,'blend',RULES,Blended)
