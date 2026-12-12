"""Recover verified remote outputs, refresh the local table, and stop when the screen is complete."""
import os
from pathlib import Path
import subprocess
import time

import report

ROOT=Path(__file__).resolve().parent
SOCKET=Path(os.getenv('LAB_GATEWAY_SOCKET',f'/tmp/daphna-lab-ssh-{os.getuid()}/gateway.sock'))


def main():
    last=None
    while True:
        if not SOCKET.is_socket():
            current=('awaiting authenticated Phoenix socket',)
        elif subprocess.run(['bash',str(ROOT/'sync.sh')],check=False).returncode:
            current=('waiting to collect from Phoenix',)
        else:
            report.main()
            _,mine=report.load()
            n_mlp=int((mine.metric.eq('mlp')&mine.budget.isin(report.CHECK)).sum());n_nn=int(mine.metric.eq('one_nn').sum())
            current=('collected native four-budget and raw 1NN',n_mlp,n_nn)
            if (n_mlp,n_nn)==(464,1624):
                print('All complete: 464 native checkpoints and 1624 raw 1NN checkpoints.',flush=True);return
        if current!=last:
            print(*current,flush=True);last=current
        time.sleep(55)


if __name__=='__main__':main()
