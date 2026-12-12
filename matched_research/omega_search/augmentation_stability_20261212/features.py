"""Extract only flipped training images after replaying canonical encoder outputs."""
import hashlib,json,pickle,sys
from pathlib import Path
import numpy as np
import torch

ROOT=Path(__file__).resolve().parent
LAB=ROOT.parent
CACHE=Path('/private/tmp/flip-agreement-20261212')
CIF=Path('/private/tmp/gv-full-simclr-20261211')
SMALL=Path('/private/tmp/gv-local-simclr-20261211')
STL=Path('/private/tmp/graph-weight-stl10/inputs')

def digest(p,alg='sha256'):
    with p.open('rb') as f:return hashlib.file_digest(f,alg).hexdigest()

@torch.inference_mode()
def extract(name):
    base=CACHE/name;base.mkdir(parents=True,exist_ok=True)
    target=base/'flipped.npy';audit=ROOT/name/'features.json';audit.parent.mkdir(exist_ok=True)
    if target.exists() and audit.exists():assert digest(target)==json.loads(audit.read_text())['flipped_sha256'];return
    if name=='cifar':
        sys.path.insert(0,str(LAB/'graph_variance_weight_20261211/local_simclr'));import extract as stock
        ck=Path('/private/tmp/cov-simclr-cifar100.pth.tar');meta=json.loads((LAB/'graph_variance_weight_20261211/portable_full/manifest.json').read_text());assert digest(ck)==meta['checkpoint_sha256']
        p=SMALL/'cifar-100-python/train';assert digest(p,'md5')=='16019d7e3df5f24257cddd939b257f8d';raw=pickle.load(p.open('rb'),encoding='bytes')
        y=np.array(raw[b'fine_labels']);np.testing.assert_array_equal(y,np.load(CIF/'train_targets.npy'));np.testing.assert_array_equal(y,np.load(SMALL/'human/clean.npy'));assert digest(SMALL/'human/human.npy')==meta['labels']['cifar100n_0']
        eligible=np.load(CIF/'eligible_rows.npy');assert digest(CIF/'eligible_rows.npy')==meta['files']['eligible_rows']
        pixels=raw[b'data'].reshape(-1,3,32,32);canonical=np.load(CIF/'train.npy',mmap_mode='r');assert digest(CIF/'train.npy')==meta['files']['train']
        mean=[.5071,.4867,.4408];deviation=[.2675,.2565,.2761];batch=128;net=stock.resnet18()['backbone'];pref='mps'
    else:
        sys.path.insert(0,str(ROOT.parents[2]/'scan/models'));from resnet_stl import resnet18
        ck=STL/'pretext.pth.tar';meta=json.loads((STL/'manifest.json').read_text());assert digest(ck)==meta['checkpoint_sha256']
        assert digest(STL/'train_X.bin','md5')==meta['input_md5']['train_X.bin'];assert digest(STL/'train_y.bin','md5')==meta['input_md5']['train_y.bin']
        np.testing.assert_array_equal(np.fromfile(STL/'train_y.bin',dtype=np.uint8).astype(np.int64)-1,np.load(STL/'train_targets.npy'))
        pixels=np.memmap(STL/'train_X.bin',dtype='uint8',mode='r',shape=(5000,3,96,96)).transpose(0,1,3,2)
        eligible=np.arange(len(pixels));canonical=np.load(STL/'train_features.npy',mmap_mode='r');assert digest(STL/'train_features.npy')==meta['files']['train_features']
        mean=[.485,.456,.406];deviation=[.229,.224,.225];batch=64;net=resnet18()['backbone'];pref='cpu'
    torch.set_num_threads(2);device='mps' if pref=='mps' and torch.backends.mps.is_available() else 'cpu'
    state=torch.load(ck,map_location='cpu',weights_only=True);state=state.get('model',state)
    net.load_state_dict({k.removeprefix('backbone.'):v for k,v in state.items() if k.startswith('backbone.')},strict=True);net.eval().to(device)
    mu=torch.tensor(mean,device=device)[None,:,None,None];sigma=torch.tensor(deviation,device=device)[None,:,None,None]
    tmp=base/'flipped.pending.npy';output=np.lib.format.open_memmap(tmp,mode='w+',shape=(len(eligible),512),dtype=np.float32)
    pos=np.zeros(len(pixels),int);pos[eligible]=np.arange(len(eligible));included=np.zeros(len(pixels),bool);included[eligible]=True
    err=0.;worst=1.;sensitivity=[]
    for i in range(0,len(pixels),batch):
        rows=np.arange(i,min(len(pixels),i+batch));im=torch.from_numpy(pixels[rows].copy()).to(device).float()/255.
        orig=net((im-mu)/sigma).cpu().numpy();reference=canonical[rows]
        np.testing.assert_allclose(orig,reference,rtol=1e-4,atol=4e-5)
        err=max(err,float(np.max(abs(orig-reference))));unit=lambda x:x/np.linalg.norm(x,axis=1,keepdims=True)
        worst=min(worst,float(np.min((unit(orig.astype(float))*unit(reference.astype(float))).sum(1))))
        flipped=net((im.flip(-1)-mu)/sigma).cpu().numpy();good=included[rows];output[pos[rows[good]]]=flipped[good]
        sensitivity.extend((unit(orig[good])*unit(flipped[good])).sum(1).tolist())
        if i%(batch*64)==0:print(name,'verified/extracted',i,'of',len(pixels),flush=True)
    assert min(sensitivity)<.999 and np.isfinite(output).all() and np.linalg.norm(output,axis=1).min()>0
    output.flush();del output;tmp.replace(target)
    audit.write_text(json.dumps(dict(bank=name,input_training_images=len(pixels),eligible=len(eligible),canonical_rows_replayed=len(pixels),
      max_abs_difference=err,min_canonical_cosine=worst,canonical_flipped_cosine_quantiles=np.quantile(sensitivity,[0,.1,.5,.9,1]).tolist(),
      flipped_sha256=digest(target),canonical_sha256=digest(CIF/'train.npy' if name=='cifar' else STL/'train_features.npy'),
      encoder_sha256=digest(ck),device=device,transform='torch.flip pixel width (-1) prior to identical normalization',test_rows_extracted=0),indent=2)+'\n')
    print(name,'complete',flush=True)

if __name__=='__main__':extract(sys.argv[1])
