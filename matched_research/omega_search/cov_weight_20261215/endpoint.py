"""Use the same calibrated uncertainty on the candidate or on both ends."""
import sys
import numpy as np
import resolved

RULES=['shared_unc','center_unc']


def factors(rule,u):
    if rule=='center_unc':return u,np.ones_like(u)
    if rule=='shared_unc':
        v=np.sqrt(u)
        return v,v
    raise ValueError(rule)


def history(b,c,m):
    return resolved.history(b,c,m,'endpoint')


def lock():
    resolved.lock('endpoint',RULES)


if __name__=='__main__':
    if sys.argv[1]=='lock':lock()
    else:
        methods=sys.argv[3:] or ['calibrated',*RULES]
        assert set(methods).issubset(['calibrated',*RULES])
        resolved.generate(sys.argv[1],sys.argv[2],methods,'endpoint',factors)
