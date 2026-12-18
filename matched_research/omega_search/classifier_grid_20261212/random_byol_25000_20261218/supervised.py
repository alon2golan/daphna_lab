"""Fully supervised CIFAR ResNet-18 from scratch on each random prefix."""
from pathlib import Path
import copy
import hashlib
import pickle
import numpy as np
import torch
from torch import nn
from scan.models.resnet_cifar import resnet18


def images(split, labels, pin):
    path = Path('/cs/dataset/CIFAR/cifar-100-python') / split
    with path.open('rb') as f:
        assert hashlib.md5(f.read()).hexdigest() == pin
        f.seek(0)
        raw = pickle.load(f, encoding='bytes')
    np.testing.assert_array_equal(raw[b'fine_labels'], labels)
    return raw[b'data'].reshape(len(labels), 3, 32, 32)


def normalize(raw):
    x = torch.from_numpy(raw).to('cuda', dtype=torch.float32).div_(255)
    mean = x.new_tensor([.5071, .4867, .4408])[None, :, None, None]
    std = x.new_tensor([.2675, .2565, .2761])[None, :, None, None]
    return x.sub_(mean).div_(std).contiguous(memory_format=torch.channels_last)


def augment(x):
    # Independent 32x32 crops from reflect-padded 40x40 images, then horizontal flips.
    n = len(x)
    rows = torch.arange(n, device=x.device)[:, None, None]
    axis = torch.arange(32, device=x.device)
    top, left = torch.randint(9, (2, n, 1, 1), device=x.device)
    flip = torch.rand((n, 1, 1), device=x.device) < .5
    cols = torch.where(flip, 31-axis, axis)
    return x[rows, top + axis[:, None], left + cols].permute(0, 3, 1, 2)


@torch.no_grad()
def correct(model, x, target):
    model.eval()
    pred = torch.cat([model(batch).argmax(1) for batch in x.split(256)])
    return int((pred == target).sum().item())


def fit(rows, y, val, clean, truth):
    torch.manual_seed(0)
    train = images('train', clean, '16019d7e3df5f24257cddd939b257f8d')
    test = images('test', truth, 'f0ef6b0ae62326f3e7ffdfab6717acfc')
    assert len(rows) == len(y) and not np.intersect1d(rows, val).size
    x = nn.functional.pad(normalize(train[rows]), (4,)*4, mode='reflect').permute(0, 2, 3, 1)
    target = torch.as_tensor(y, device='cuda', dtype=torch.long)
    vx = normalize(train[val])
    vy = torch.as_tensor(clean[val], device='cuda')
    model = nn.Sequential(resnet18()['backbone'], nn.Linear(512, 100))
    model = model.cuda().to(memory_format=torch.channels_last)
    epochs = 200
    opt = torch.optim.SGD(model.parameters(), lr=.1, momentum=.9, weight_decay=5e-4)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    scaler = torch.amp.GradScaler('cuda')
    best = -1
    for epoch in range(1, epochs+1):
        model.train()
        for idx in torch.randperm(len(rows), device='cuda').split(128):
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda'):
                loss = nn.functional.cross_entropy(model(augment(x[idx])), target[idx])
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        schedule.step()
        if epoch % 5 == 0:
            count = correct(model, vx, vy)
            if count > best:
                best, chosen = count, epoch
                state = copy.deepcopy(model.state_dict())
            print('epoch', epoch, 'validation', count, 'best', best)
    model.load_state_dict(state)
    assert best > 0 and all(torch.isfinite(v).all() for v in state.values())
    hits = correct(model, normalize(test), torch.as_tensor(truth, device='cuda'))
    return dict(correct=hits, epochs=epochs, epoch=chosen, validation_correct=best)
