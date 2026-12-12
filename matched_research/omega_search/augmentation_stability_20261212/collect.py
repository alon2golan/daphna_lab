"""Collect the two running arrays, verify paired outputs, and stop at full coverage."""
import argparse
import csv
import subprocess
import time
from pathlib import Path

import report
import write_results


ROOT = Path(__file__).resolve().parent
ARMS = {'unit', 'flip', 'neighbor', 'permuted', 'maxherding', 'uherding', 'released_uherding', 'typiclust'}
EXPECTED = {'cifar': 10 * 14, 'stl': 17 * 14}


def main(watch):
    while True:
        synced = subprocess.run(['bash', str(ROOT / 'sync.sh')], check=False).returncode == 0
        if synced:
            report.main()
            write_results.main()
            with (ROOT / 'coverage.csv').open() as f:
                coverage = {(p['bank'], p['method']): int(p['cells'])
                            for p in csv.DictReader(f) if p['metric'] == 'mlp'}
            assert all(0 < total <= EXPECTED[bank] for (bank, _), total in coverage.items())
            print('Native rows', sum(coverage.values()), '/', len(ARMS) * sum(EXPECTED.values()), flush=True)
            if all(coverage.get((bank, arm)) == total for bank, total in EXPECTED.items() for arm in ARMS):
                print('All eight arms have the complete matching 14-budget grid.', flush=True)
                return
        if not watch:
            if not synced:
                raise SystemExit('Phoenix transfer failed')
            return
        time.sleep(55)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--watch', action='store_true')
    main(parser.parse_args().watch)
