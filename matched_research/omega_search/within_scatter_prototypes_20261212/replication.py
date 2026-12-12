"""Recreate the archived symmetric follow-up draws and check each full-vector SHA before use."""
import csv
import importlib.util
import io
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from bank_io import ROOT,P,sha
import hashlib

DRAWS=(2026121201,2026121202)


def inputs(draw,case,eligible):
    assert draw in DRAWS and case in ('sym20','sym30','sym40','sym50')
    src=Path('/Users/tomno/.codex/worktrees/cifar100-herding-20261119/daphna_lab/deep_al/pycls/datasets/noisy_dataset.py')
    assert sha(src)=='d6595a6cf2cc6466e27503be1291f8af6cc3efee8b09e9fe43e3c3fe97b4ebd6'
    spec=importlib.util.spec_from_file_location('original_ordinary_noise',src)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    train=np.load('/private/tmp/gv-full-simclr-20261211/train_targets.npy')
    np.testing.assert_array_equal(train,np.load('/private/tmp/gv-local-simclr-20261211/human/clean.npy'))
    class Data:
        targets=train
        def __len__(self):return len(self.targets)
    labels=module.NoisyDataset(dataset=Data(),noise_type='sym',noise_rate=int(case[3:])/100,num_classes=100,seed=draw).noisy_labels
    with io.BytesIO() as stream:
        np.save(stream,labels);pin=hashlib.sha256(stream.getvalue()).hexdigest()
    orig=P/'prototype_maxherding_20261211/confirmation'/str(draw)/'simclr'
    cert=json.loads((orig/'manifest.json').read_text())
    assert pin==cert['annotations'][case]
    rows={int(r['budget']):r for r in csv.DictReader((orig/'readouts.csv').open()) if r['condition']==case}
    return pin,labels[eligible],rows
