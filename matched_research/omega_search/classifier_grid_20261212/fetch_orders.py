"""Stage original public-benchmark selection histories, without storing raw arrays in git."""
from pathlib import Path
import os
import subprocess
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'selection_pilot_20261212'))
from fetch import CACHE, P, metadata


def source(bank,arm,condition='clean'):
    if bank=='byol':
        if arm=='probcover':
            return P/'cifar100_probcover_all_20261202/runs/clean/probcover/history.npz'
        base=P/'cifar100_herding_20261119/study'
        if condition in ('sym40','asym40'):
            base=P/'cifar100_grid_fill_20261201'
        if condition=='cifar100n':
            base=P/'cifar100n_expansion_20261129/herding/reference'
        return base/f'trajectories/{condition}_{arm}/inputs_2000/partitions/labeled_indices.npy'
    group='clean' if bank=='imagenet50' else 'geometry'
    return Path(metadata(bank)['source'])/'orders'/group/(arm+'.npz')


if __name__=='__main__':
    os.umask(0o077)
    assert CACHE.is_dir() and not CACHE.is_symlink() and CACHE.stat().st_uid==os.getuid()
    files=[source(b,m) for b in ('simclr','byol','imagenet50') for m in ('probcover','maxherding')]
    files += [source('byol','uherding',c) for c in metadata('byol')['annotations']]
    anchor=Path('/cs/labs/daphna')
    for f in files:
        (CACHE/f.relative_to(anchor)).parent.mkdir(mode=0o700,parents=True,exist_ok=True)
    host='tomn@phoenix-gw.cs.huji.ac.il'
    ssh=f'ssh -o BatchMode=yes -o ConnectTimeout=12 -S /tmp/daphna-lab-ssh-{os.getuid()}/gateway.sock'
    args=[f'{host}:{anchor}/./{f.relative_to(anchor)}' for f in files]
    subprocess.run(['rsync','-rLtR','--no-implied-dirs','-e',ssh,*args,str(CACHE)+'/'], check=True)
    print('Staged',len(files),'original selection files.')
