"""Fixed continuation of the single rule chosen by the predeclared screen."""
import sys
from evidence import select,lock,FIXED
from evidence_cpu import NEW
OTHERS=['barlow','moco']
if __name__=='__main__':
    for b in sys.argv[1:]:
        if b=='lock':
            lock('extend',OTHERS,[NEW])
            lock('extra',FIXED,[NEW])
        else:
            if b in OTHERS:select(b,'extend',[NEW])
            select(b,'extra',[NEW])
