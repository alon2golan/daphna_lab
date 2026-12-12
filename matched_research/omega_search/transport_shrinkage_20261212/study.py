"""Run four balanced-transport readouts on one frozen native MaxHerding label set."""
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

from transport import ARMS, fit, initial_transform, predict, prepare


ROOT = Path(__file__).resolve().parent
CASES = ('clean','sym20','sym30','sym40','sym50','asym20','asym30','asym40','asym50','cifar100n')
CORE = (100,400,800,1400)


def save(path, record):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(record, indent=2) + '\n')
    temp.replace(path)


@torch.inference_mode()
def run(bank, shard):
    projects = ROOT.parent
    sys.path.insert(0, str(projects/'prototype_maxherding_20261211'))
    from maxhead import membership, native_archive, t
    t.CASES = CASES
    raw, official, test_sets, eligible, order, observed, hashes = native_archive(bank)
    truth = test_sets['official_test'][1]
    assert len(raw)==(57847 if bank=='imagenet50' else 45000) and len(set(order))==len(order)==1400
    assert ('cifar100n' in observed) == (bank!='imagenet50')
    archived={}
    for source in [projects/'prototype_maxherding_20261211',projects/'prototype_asymmetric_20261211']:
        with (source/bank/'accuracy.csv').open() as handle:
            for row in csv.DictReader(handle):
                if row.get('draw','0')=='0' and row.get('sample','official_test')=='official_test':
                    archived[row['condition'],int(row['budget'])]=row
    folder = ROOT/bank
    folder.mkdir(exist_ok=True)
    cells = folder/'cells'
    cells.mkdir(exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    device = torch.device('cuda')
    nonnegative = np.min(raw).item()>=0
    feature = lambda x: initial_transform(torch.tensor(np.asarray(x),dtype=torch.float32,device=device),nonnegative)
    x,z = feature(raw),feature(official)
    if not torch.isfinite(x).all() or not torch.isfinite(z).all():
        raise ValueError('Invalid transformed features on this fixed bank')
    save(folder/f'inputs-{shard}.json',dict(bank=bank, train_min=float(np.min(raw)),test_min=float(np.min(official)),
         transform='sqrt' if nonnegative else 'identity',train=len(raw),dim=raw.shape[1],test=len(truth),
         train_hash=hashlib.sha256(np.ascontiguousarray(raw).view(np.uint8)).hexdigest(),
         test_hash=hashlib.sha256(np.ascontiguousarray(official).view(np.uint8)).hexdigest(),
         test_labels_hash=hashlib.sha256(np.ascontiguousarray(truth).view(np.uint8)).hexdigest(),
         annotations=hashes,order_hash=hashlib.sha256(np.asarray(eligible[order],dtype='<i8').tobytes()).hexdigest(),
         torch_version=str(torch.__version__),gpu=torch.cuda.get_device_name()))
    if shard<len(CORE):
        budgets = [CORE[shard]]
    else:
        budgets = [b for b in range(100,1401,100) if b not in CORE][shard-4::2]
    for budget in budgets:
        rows=order[:budget]
        hard, soft, test = prepare(x,z,torch.as_tensor(rows,dtype=torch.long,device=device))
        for case,labels in observed.items():
            if case!='clean' and budget not in CORE:
                continue
            observed_labels=labels[rows]
            key=membership(eligible[rows],observed_labels)
            archive=archived[case,budget]
            assert archive['membership_key']==key and archive['annotation_sha256']==hashes[case]
            path=cells/f'{case}-{budget}.json'
            if path.exists():
                previous=json.loads(path.read_text())
                assert previous['membership_key']==key and previous['annotation_sha256']==hashes[case]
                assert path.with_suffix('.npz').is_file()
                continue
            results={}; arrays={}
            for arm in ARMS:
                classes,centers,dual,fraction,stats=fit(hard,soft,torch.tensor(observed_labels,device=device),arm)
                predictions=predict(test,classes,centers,dual).cpu().numpy()
                results[arm]={**stats, 'accuracy':float(100*np.mean(predictions==truth))}
                arrays[arm+'_prediction']=predictions.astype('int16')
                arrays[arm+'_fraction']=fraction.cpu().numpy()
                arrays[arm+'_log_dual']=dual.cpu().numpy()
            arrays['classes']=classes.cpu().numpy()
            pending=path.with_suffix('.tmp.npz')
            np.savez_compressed(pending,**arrays)
            pending.replace(path.with_suffix('.npz'))
            save(path,dict(bank=bank,condition=case,budget=budget,seed=0,membership_key=key,
                 annotation_sha256=hashes[case], test_count=len(truth), results=results))
            print(bank,case,budget,{arm:round(results[arm]['accuracy'],2) for arm in ARMS},flush=True)


if __name__=='__main__':
    run(sys.argv[1],int(sys.argv[2]))
