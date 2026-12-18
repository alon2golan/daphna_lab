"""The same random supervised control on ImageNet50. Use the bank's exact raw file manifest."""
import copy
import os
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn
from torchvision import models, transforms
from PIL import Image
from common import checked, read, arr
from inputs import write_json
from random_grid import ROOT, PAIRS, SCHEDULE, prefix

CACHE=ROOT/'raw_random'
CASES=[c for b,c in PAIRS if b=='imagenet50']


def prepare(m,order,val):
    bank=Path(m['train']).parent
    CACHE.mkdir(exist_ok=True)
    transform=transforms.Compose([transforms.Resize(256),transforms.CenterCrop(256)])
    for split,subset in [('train',order),('validation',val),('test',np.arange(2500))]:
        test=split=='test'
        name='test' if test else 'train'
        folder=Path('/cs/dataset/ILSVRC2012/dist')/('val' if test else 'train')
        metadata=read(bank/f'{name}_manifest.json')
        paths=(bank/f'{name}_files.txt').read_text().splitlines()
        assert len(set(paths))==len(paths)==metadata['rows']
        targets=np.load(bank/f'{name}_targets.npy')
        np.testing.assert_array_equal([metadata['classes'].index(Path(p).parent.name) for p in paths],targets)
        tmp=CACHE/(split+'.pending.npy')
        pixels=np.lib.format.open_memmap(tmp,mode='w+',dtype=np.uint8,shape=(len(subset),256,256,3))
        for j,i in enumerate(subset):
            with Image.open(folder/paths[i]) as im:
                pixels[j]=np.asarray(transform(im.convert('RGB')))
            if j%1000==0:print(split,j)
        pixels.flush()
        del pixels
        tmp.replace(CACHE/(split+'.npy'))
        np.save(CACHE/(split+'_ids.npy'),subset)


def images(split,ids):
    np.testing.assert_array_equal(np.load(CACHE/(split+'_ids.npy'))[:len(ids)],ids)
    return torch.from_numpy(np.load(CACHE/(split+'.npy'),mmap_mode='c')[:len(ids)])


def fit(rows,y,val,clean,truth):
    torch.manual_seed(0)
    x=images('train',rows)
    vx=images('validation',val)
    vy=torch.as_tensor(clean[val],device='cuda')
    labels=torch.as_tensor(y,device='cuda',dtype=torch.long)
    mean=torch.tensor([.485,.456,.406],device='cuda')
    std=torch.tensor([.229,.224,.225],device='cuda')
    def process(t,training=False):
        if training:
            n=len(t)
            top,left=torch.randint(33,(2,n,1,1),device='cuda')
            axis=torch.arange(224,device='cuda')
            cols=torch.where(torch.rand(n,1,1,device='cuda')<.5,223-axis,axis)
            t=t[torch.arange(n,device='cuda')[:,None,None],top+axis[:,None],left+cols]
        else:
            t=t[:,16:240,16:240]
        return ((t.float()/255-mean)/std).permute(0,3,1,2)
    net=models.resnet18(weights=None,num_classes=50).cuda().to(memory_format=torch.channels_last)
    @torch.no_grad()
    def hits(data,target):
        net.eval()
        pred=torch.cat([net(process(block.cuda())).argmax(1) for block in data.split(128)])
        return int((pred==target).sum().item())
    opt=torch.optim.SGD(net.parameters(),lr=.1,momentum=.9,weight_decay=1e-4)
    lr=torch.optim.lr_scheduler.CosineAnnealingLR(opt,90)
    scaler=torch.amp.GradScaler('cuda')
    best=-1
    for epoch in range(1,91):
        net.train()
        for ids in torch.randperm(len(x)).split(128):
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda'):
                loss=nn.functional.cross_entropy(net(process(x[ids].cuda(),True)),labels[ids.cuda()])
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        lr.step()
        if epoch%5==0:
            score=hits(vx,vy)
            if score>best:
                best,chosen,state=score,epoch,copy.deepcopy(net.state_dict())
            print('epoch',epoch,'validation',score)
    net.load_state_dict(state)
    assert best>0 and all(torch.isfinite(v).all() for v in state.values())
    correct=hits(images('test',np.arange(len(truth))),torch.as_tensor(truth,device='cuda'))
    return dict(correct=correct,epoch=chosen,epochs=90,validation_correct=best)


def main(idx):
    torch.set_num_threads(1)
    m,el=checked('imagenet50')
    order=np.random.default_rng(0).permutation(len(el))[:10000]
    val=np.load(Path(m['source'])/'inputs/validation.npy')
    np.testing.assert_array_equal(np.sort(np.r_[el,val]),np.arange(64274))
    if idx<0:
        return prepare(m,el[order],val)
    case=CASES[idx%len(CASES)]
    n=SCHEDULE[idx//len(CASES)]
    dst=ROOT/'scores/supervised/imagenet50'/f'{case}_{n}.json'
    if dst.exists():return
    meta,_,rows,y=prefix(m,el,'imagenet50',case,order,n,arr(*m['annotations'][case]))
    truth=arr(Path(m['view'])/'test_targets.npy',m['test_targets_sha256'])
    result=fit(rows,y,val,arr(*m['annotations']['clean']),truth)
    write_json(dst,dict(**meta,**result,supervised=100*result['correct']/len(truth)))


if __name__=='__main__':main(int(sys.argv[1]))
