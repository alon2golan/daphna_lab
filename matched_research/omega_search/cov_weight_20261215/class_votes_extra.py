"""Use only the two shortlisted weights for extra noise settings."""
import sys
from class_votes import generate,lock
from class_vote_cpu import SELECTED

if __name__=='__main__':
    for b in sys.argv[1:]:
        if b=='lock':lock('extra')
        else:generate(b,'extra',SELECTED)
