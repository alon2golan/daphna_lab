"""Keep ablations aligned with the ongoing two fresh CPU source solves."""
import csv,subprocess,sys,time
from pathlib import Path

ROOT=Path(__file__).resolve().parent


def count(path):
    if not path.exists():return 0
    with path.open() as f:return sum(1 for _ in csv.DictReader(f))


def main():
    while True:
        for selector in ('maxherding','probcover'):
            raw=count(ROOT/'fresh'/selector/'accuracy.csv');split=count(ROOT/'class_balance'/'fresh'/selector/'accuracy.csv')
            if raw>split:subprocess.run([sys.executable,str(ROOT/'decompose.py'),'fresh',selector],check=True)
        subprocess.run([sys.executable,str(ROOT/'report.py')],check=True)
        subprocess.run([sys.executable,str(ROOT/'class_balance/report.py')],check=True)
        totals=[count(ROOT/'class_balance'/'fresh'/s/'accuracy.csv') for s in ('maxherding','probcover')]
        print('Fresh replayed source decompositions',totals,flush=True)
        if totals==[140,140]:return
        time.sleep(50)


if __name__=='__main__':main()
