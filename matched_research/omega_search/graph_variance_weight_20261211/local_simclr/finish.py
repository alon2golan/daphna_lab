"""Refresh paired tables as orders finish; fill U readouts omitted before a history was ready."""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from nearest import DATA,ROOT,CASES
from report import report


def run():
    count=-1
    expected=4*len(CASES)*5
    while True:
        complete=sum(p.stat().st_size==11328 for p in (DATA/"orders").glob("uherding_*.npy"))
        if complete!=count:
            subprocess.run([sys.executable,str(ROOT/"nearest.py")],check=True);count=complete
        report()
        fixed=[p for p in (ROOT/"native").glob("*.json") if json.loads(p.read_text())["method"]!="uherding"]
        if complete==len(CASES) and len(fixed)==expected:
            # The first pass may still be emitting the final U row, so allow it to finish.
            time.sleep(20)
            subprocess.run([sys.executable,str(ROOT/"native.py"),"fit"],check=True)
            subprocess.run([sys.executable,str(ROOT/"nearest.py")],check=True)
            report()
            break
        time.sleep(35)


if __name__=="__main__":run()
