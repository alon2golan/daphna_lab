"""Exploratory replication after the first two unshared MaxHerding repeats."""
import sys
from ablate import run,third_seed

if __name__=="__main__":
    if len(sys.argv)==1:
        for entry in third_seed():print(*entry)
    else:
        run(int(sys.argv[1]),extra=True)
