"""Repeat the same lab CPU protocol on the single shortlisted combination."""
import sys
from evidence_cpu import fit,report
if __name__=='__main__':
    if sys.argv[1]=='report':report('blend','times')
    else:fit(sys.argv[1],*map(int,sys.argv[2:]),phase='blend',method='times')
