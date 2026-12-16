"""Single-weight transfers, plus product MLPs in the two secondary banks."""
import sys
from evidence_blend import Blended
from evidence_follow import OTHERS
from evidence_cpu import report,fit
from evidence_direct import select,lock,score
if __name__=='__main__':
    for b in sys.argv[1:]:
        if b=='lock':lock('product')
        elif b=='score':score('product','times')
        elif b=='report':report('hold','times',OTHERS)
        elif b.startswith('fit_'):
            assert b[4:] in OTHERS
            fit(b[4:],phase='hold',method='times')
        else:select(b,'product','times',Blended)
