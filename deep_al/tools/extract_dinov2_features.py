"""Extract frozen DINOv2 CLS-token features for CIFAR-10 / CIFAR-100.

Writes <out_dir>/<dataset lower>_<tag>/{train,test}_features.npy (float32, not L2-normalized;
load_features normalizes) in torchvision's index order, so rows line up with lSet/uSet indices.
Point $DEEP_AL_DINOV2_DIR at <out_dir> and run train_al.py with --features_tag <tag>.

Example (from the repo root):
    python -m deep_al.tools.extract_dinov2_features --dataset CIFAR10 --data-root ./data \
        --out-dir /cs/labs/daphna/<user>/representations_bank --model dinov2_vits14
"""
import argparse
import json
import os

import numpy as np
import torch
import torchvision
from torch.utils.data import DataLoader
from torchvision import transforms

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
DATASETS = {'CIFAR10': torchvision.datasets.CIFAR10, 'CIFAR100': torchvision.datasets.CIFAR100}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--dataset', required=True, choices=sorted(DATASETS))
    p.add_argument('--data-root', required=True, help='torchvision CIFAR root (downloaded if missing)')
    p.add_argument('--out-dir', required=True, help='feature bank root; export it as $DEEP_AL_DINOV2_DIR')
    p.add_argument('--model', default='dinov2_vits14', help='torch.hub DINOv2 entry point')
    p.add_argument('--tag', default=None, help="features tag (default: 'dinov2' for vits14, else the model name)")
    p.add_argument('--repo', default='facebookresearch/dinov2', help='torch.hub repo or local clone directory')
    p.add_argument('--image-size', default=224, type=int)
    p.add_argument('--batch-size', default=256, type=int)
    p.add_argument('--num-workers', default=4, type=int)
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    return p.parse_args()


@torch.no_grad()
def extract(model, dataset, batch_size, num_workers, device):
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    feats = []
    for i, (x, _) in enumerate(loader):
        feats.append(model(x.to(device)).float().cpu().numpy())
        if i % 20 == 0:
            print(f'  batch {i + 1}/{len(loader)}', flush=True)
    return np.concatenate(feats).astype(np.float32)


def main():
    args = parse_args()
    tag = args.tag or ('dinov2' if args.model == 'dinov2_vits14' else args.model)
    out_dir = os.path.join(args.out_dir, f'{args.dataset.lower()}_{tag}')
    os.makedirs(out_dir, exist_ok=True)

    source = 'local' if os.path.isdir(args.repo) else 'github'
    kwargs = {} if source == 'local' else {'trust_repo': True, 'skip_validation': True}
    model = torch.hub.load(args.repo, args.model, source=source, **kwargs).to(args.device).eval()

    transform = transforms.Compose([
        transforms.Resize(args.image_size, interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    for split, train in (('train', True), ('test', False)):
        ds = DATASETS[args.dataset](args.data_root, train=train, transform=transform, download=True)
        print(f'{args.dataset} {split}: {len(ds)} images -> {args.model}', flush=True)
        feats = extract(model, ds, args.batch_size, args.num_workers, args.device)
        path = os.path.join(out_dir, f'{split}_features.npy')
        np.save(path, feats)
        np.save(os.path.join(out_dir, f'{split}_labels.npy'), np.asarray(ds.targets, dtype=np.int64))
        print(f'  wrote {path} {feats.shape}', flush=True)

    with open(os.path.join(out_dir, 'meta.json'), 'w') as f:
        json.dump({'dataset': args.dataset, 'model': args.model, 'repo': args.repo, 'tag': tag,
                   'image_size': args.image_size, 'resize': 'bicubic', 'normalization': 'imagenet',
                   'feature': 'x_norm_clstoken', 'l2_normalized': False}, f, indent=2)


if __name__ == '__main__':
    main()
