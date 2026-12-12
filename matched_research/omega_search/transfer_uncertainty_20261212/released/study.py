"""Reuse the pinned, certified native released U-Herding experiment. Only omega changes."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np

from weights import selector, selfcheck, sha

ROOT = Path(__file__).resolve().parent
PROJECTS = Path('/cs/labs/daphna/tomn/projects')
PRIOR = PROJECTS/'classifier_leverage_20261212'
PROTO = PROJECTS/'prototype_transfer_20261211'
sys.path.insert(0,str(PRIOR))


def import_pinned():
    path=PRIOR/'study.py'
    assert hashlib.sha256(path.read_bytes()).hexdigest()=='b606a888ac474ce3c728ed08e1a7f43acba49b817a9ad72bfa81c9b04ea7cdeb'
    spec=importlib.util.spec_from_file_location('published_trajectory',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    module.ROOT=ROOT
    return module


# The published pipeline imports its own weights.py. Keep the two modules isolated.
sys.modules.pop('weights',None)
sys.path[:]=[v for v in sys.path if Path(v or '.').resolve()!=ROOT]
lab=import_pinned()
METHODS=('transfer_tv','neighbor_conf','point_conf')
BANKS=('imagenet50','byol','simclr')
CASES=lab.CASES
lab.METHODS=(*METHODS,'paired_margin')


def geometry(bank):
    folder=ROOT/bank; folder.mkdir(parents=True,exist_ok=True)
    lab.transfer.CASES=CASES
    _,src,view,eligible,annotations,observed,_=lab.transfer.archive(bank)
    archive=PROTO/'confirmation'/bank/'geometry/neighbors.npy'
    pin=lab.transfer.read(PROTO/bank/'audit.json')['raw_neighbor_order_sha256']
    if archive.is_file(): near=np.load(archive)
    else: near=lab.transfer.neighbors(np.load(view/'train_features.npy',mmap_mode='r'))
    assert near.shape==(len(eligible),13) and sha(near.astype('<i4'))==pin
    assert not (near==np.arange(len(eligible))[:,None]).any()
    np.save(folder/'neighbors.npy',near.astype(np.int32))
    lab.journal(folder/'neighbors.json',dict(bank=bank,feature_sha256=lab.transfer.sha(view/'train_features.npy'),
        eligible_sha256=lab.transfer.sha(src/'inputs/eligible.npy'),neighbor_sha256=pin,source=str(archive) if archive.is_file() else 'exact eligible cosine replay',n=len(eligible)))
    if bank!='byol':return
    # BYOL release is stored as separate original 100-label rounds. Stitch history without retraining.
    for case in CASES:
        archive=lab.RELEASE/'trajectories'/(case+'_released_uherding_byol')
        dest=folder/'reference'/case;dest.mkdir(parents=True,exist_ok=True)
        local=[];known=[];rng=np.random.RandomState(0);left=np.arange(len(eligible))
        for b in lab.BUDGETS:
            source=archive/f'query_{b:04d}'
            with np.load(source/'history.npz') as ds:
                np.testing.assert_array_equal(ds['previous'],np.asarray(local,dtype=int))
                q=ds['picked'];can=ds['candidate'];y=ds['answers']
            np.testing.assert_array_equal(can,rng.permutation(left)[:len(can)])
            assert len(q)==len(np.unique(q))==100 and np.isin(q,can).all()
            np.testing.assert_array_equal(y,observed[case][q]);local.extend(q);known.extend(y);left=np.setdiff1d(left,q)
            link=dest/f'{b:04d}'
            if not link.exists():link.symlink_to(source,target_is_directory=True)
        local=np.asarray(local,dtype=int);known=np.asarray(known,dtype=int)
        lab.worker.study.save_npz(dest/'order.npz',local=local,rows=eligible[local],known=known)
    print(bank,'all 140 original history and observed label checkpoints verified',flush=True)


class Experiment(lab.Experiment):
    def __init__(self,bank,case):
        if bank!='byol':
            super().__init__(bank,case)
        else:
            # Route only the BYOL reference order to its original release-specific storage.
            lab.transfer.CASES=CASES
            _,src,view,self.eligible,ann,obs,self.truth=lab.transfer.archive(bank)
            self.bank=bank;self.case=case;self.folder=ROOT/bank; self.annotation=ann[case][1]
            self.oracle=lab.worker.AcquiredOracle(ann[case][0],self.eligible,self.annotation)
            self.x=np.load(view/'train_features.npy',mmap_mode='r');self.test=np.load(view/'test_features.npy',mmap_mode='r')
            self.unit=lab.worker.a.unit_features(self.x)
            self.ds=lab.torch.utils.data.TensorDataset(lab.torch.from_numpy(self.unit),lab.torch.zeros(len(self.unit),dtype=lab.torch.long))
            lab.use_copied_inputs(lab.worker.evaluate.inputs)
            _,eligible,self.cfg=lab.worker.load_data(src,lab.worker.checked_plan(src));np.testing.assert_array_equal(self.eligible,eligible)
            assert (self.cfg.RNG_SEED,self.cfg.OPTIM.MAX_EPOCH,self.cfg.MODEL.NUM_CLASSES)==(0,300,100)
            self.lib=lab.binding(bank);self.base,self.count=self.lib['released_selector'](self.x)
            self.prior_rounds=self.folder/'reference'/case;self.archive_file=self.prior_rounds/'order.npz'
            with np.load(self.archive_file) as h:
                self.archive=h['local'];np.testing.assert_array_equal(h['rows'],eligible[self.archive]);np.testing.assert_array_equal(h['known'],obs[case][self.archive])
            assert len(np.unique(self.archive))==len(self.archive)==1400
            manifest=lab.SOURCE/bank/'evaluation_manifest.json'; orig=json.loads(manifest.read_text())
            assert orig['feature_sha256']==lab.transfer.sha(view/'train_features.npy') and orig['eligible_sha256']==lab.transfer.sha(src/'inputs/eligible.npy') and orig['annotations'][case][1]==self.annotation
            dest=self.folder/'evaluation_manifest.json'
            try:dest.symlink_to(manifest)
            except FileExistsError:assert dest.resolve()==manifest.resolve()
        self.near=np.load(self.folder/'neighbors.npy',mmap_mode='r')
        assert sha(self.near)==json.loads((self.folder/'neighbors.json').read_text())['neighbor_sha256']
        lab.changed_selector=lambda base,method,trace:selector(base,method,trace,self.near)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=('geometry','certify','run','full','parent'));p.add_argument('bank',choices=BANKS);p.add_argument('index',type=int,nargs='?',default=0);a=p.parse_args()
    if a.action=='geometry':geometry(a.bank)
    elif a.action=='certify':
        selfcheck();Experiment(a.bank,'clean').certify()
    else:
        cases=CASES[:-1] if a.bank=='imagenet50' else CASES
        if a.action=='parent':
            case=cases[a.index];Experiment(a.bank,case).run('paired_margin');lab.fit(a.bank,case,'paired_margin','screen')
        else:
            method=METHODS[a.index%len(METHODS)];case=cases[a.index//len(METHODS)]
            if a.action=='run':
                Experiment(a.bank,case).run(method)
                lab.fit(a.bank,case,method,'screen')
            else:lab.fit(a.bank,case,method,'full')
