"""Stage only pinned feature vectors, selection orders and benchmark annotations in a private cache."""
from pathlib import Path
import json
import os
import subprocess
import sys

HERE = Path(__file__).resolve().parent
CACHE = Path('/private/tmp/selection-pilot-20261212')
P = Path('/cs/labs/daphna/tomn/projects')
REMOTE = 'tomn@phoenix-gw.cs.huji.ac.il'
CIFAR = P/'cifar100_covsplit_20261208'
IM = P/'imagenet50_covsplit_20261208'
ARCHIVE = HERE.parent/'graph_variance_weight_20261211'
CASE = {
    'byol': (P/'cifar100_published_controls_45k_20261129'/'inputs',
             Path('/cs/labs/daphna/itai.david/representations_bank/cifar-100_BYOL/train_features.npy'),
             P/'cifar100_probcover_all_20261202/edges.npz'),
    'simclr': (CIFAR/'simclr/npc_reference/inputs',CIFAR/'simclr_bank/train.npy',CIFAR/'simclr/geometry/radius.npz'),
    'imagenet50': (IM/'npc_reference/inputs',IM/'inputs/bank/train_features.npy',IM/'geometry/radius.npz'),
}


def metadata(bank):
    return json.loads((ARCHIVE/bank/'evaluation_manifest.json').read_text())


def names(bank):
    view,train,balls=CASE[bank]
    meta=metadata(bank)
    labels={k:Path(p[0]) for k,p in meta['annotations'].items()}
    more = [
        train.with_name('train_targets.npy'), Path(meta['source'])/'inputs/eligible.npy',
        view/'test_features.npy',view/'test_targets.npy',view/'train_targets.npy',
        P/'npc_region_agreement_20261212'/bank/'neighbors.npy',
        P/'prototype_maxherding_20261211/confirmation/2026121201'/bank/'orders/sym20/maxherding.npz',
        P/'cifar100_published_controls_45k_20261129/sources/prob_cover.py',
        *labels.values(), balls,
    ]
    if bank!='imagenet50':
        more.extend([P/'cifar100n_expansion_20261129/inputs/clean.npy',
                 Path(meta['source'])/'inputs/partitions/validation_indices.npy'])
    if bank=='byol':
        more.append(P/'cifar100_herding_20261119/study/trajectories/clean_uherding/inputs_1400/partitions/labeled_indices.npy')
    else:
        more.extend([Path(meta['source'])/f'orders/{c}/uherding.npz' for c in labels])
    return more + [train]


def stage(bank):
    os.umask(0o077)
    CACHE.mkdir(parents=True, exist_ok=True, mode=0o700)
    if not CACHE.is_dir() or CACHE.is_symlink() or CACHE.stat().st_uid!=os.getuid():
        raise RuntimeError('Expected user-owned cache')
    files = names(bank)
    ssh = f'ssh -S /tmp/daphna-lab-ssh-{os.getuid()}/gateway.sock -o BatchMode=yes -o ConnectTimeout=12'
    # Preserve paths under the lab namespace. No training images or model checkpoints.
    anchor=Path('/cs/labs/daphna')
    for f in files:
        (CACHE/f.relative_to(anchor)).parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    for group in [files[:-1],files[-1:]]:
        args = [f'{REMOTE}:{anchor}/./{f.relative_to(anchor)}' for f in group]
        subprocess.run(['rsync','-rLtR','--no-implied-dirs','--partial-dir=.progress','-e',ssh,*args,str(CACHE)+'/'],check=True)
        print(bank,len(args),'files staged',flush=True)


if __name__=='__main__':
    for bank in sys.argv[1:]:
        stage(bank)
