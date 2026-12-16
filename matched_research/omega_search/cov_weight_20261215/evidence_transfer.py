"""Evaluate the selected product over the identical suite of noise draws and encoders."""
import sys
from evidence import FIXED,lock,select
from evidence_blend import Blended
from evidence_follow import OTHERS

if __name__=='__main__':
    for b in sys.argv[1:]:
        if b=='lock':
            lock('hold',OTHERS,['times'])
            lock('noisy',FIXED,['times'])
        else:
            if b in OTHERS:select(b,'hold',['times'],Blended)
            select(b,'noisy',['times'],Blended)
