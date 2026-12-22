# This file is modified from official pycls repository

"""Model and loss construction functions."""

import copy
import os

from deep_al.pycls.core.net import SoftCrossEntropyLoss
from deep_al.pycls.models.resnet import *
from deep_al.pycls.models.vgg import *
from deep_al.pycls.models.alexnet import *

import torch
from torch import nn

from sklearn.neighbors import KNeighborsClassifier
# Supported models
_models = {
    # VGG style architectures
    'vgg11': vgg11,
    'vgg11_bn': vgg11_bn,
    'vgg13': vgg13,
    'vgg13_bn': vgg13_bn,
    'vgg16': vgg16,
    'vgg16_bn': vgg16_bn,
    'vgg19': vgg19,
    'vgg19_bn': vgg19_bn,

    # ResNet style archiectures
    'resnet18': resnet18,
    'resnet34': resnet34,
    'resnet50': resnet50,
    'resnet101': resnet101,
    'resnet152': resnet152,
    'resnext50_32x4d': resnext50_32x4d,
    'resnext101_32x8d': resnext101_32x8d,
    'wide_resnet50_2': wide_resnet50_2,
    'wide_resnet101_2': wide_resnet101_2,

    # AlexNet architecture
    'alexnet': alexnet
}

# Supported loss functions
_loss_funs = {"cross_entropy": SoftCrossEntropyLoss}


class FeaturesNet(nn.Module):
    def __init__(self, in_layers, out_layers, use_mlp=False, hidden=256, dropout=0.3):
        super().__init__()
        self.use_mlp = use_mlp
        if use_mlp:
            self.backbone = nn.Sequential(
                nn.Linear(in_layers, hidden),
                nn.BatchNorm1d(hidden),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout),
            )
            last_dim = hidden
        else:
            last_dim = in_layers
        self.final = nn.Linear(last_dim, out_layers)
        # Same contract as ResNet: when set, forward returns (embedding, logits). CoreSet uses it.
        self.penultimate_active = False

    def forward(self, x):
        if self.use_mlp:
            x = self.backbone(x)
        logits = self.final(x)
        if self.penultimate_active:
            return x, logits
        return logits


# torch.hub backbones are loaded once per process and deep-copied for each new model.
_HUB_BACKBONES = {}


def _load_dinov2_backbone(cfg, name):
    if name not in _HUB_BACKBONES:
        repo = cfg.MODEL.DINOV2_REPO
        source = 'local' if os.path.isdir(repo) else 'github'
        load_kwargs = {} if source == 'local' else {'trust_repo': True, 'skip_validation': True}
        _HUB_BACKBONES[name] = torch.hub.load(repo, name, source=source, **load_kwargs).cpu().eval()
    return copy.deepcopy(_HUB_BACKBONES[name])


class DinoV2Classifier(nn.Module):
    """Pretrained DINOv2 ViT (CLS token) plus a linear head, for end-to-end fine-tuning."""

    def __init__(self, backbone, num_classes, train_last_n_blocks=-1):
        super().__init__()
        self.backbone = backbone
        self.head = nn.Linear(backbone.embed_dim, num_classes)
        self.pretrained_backbone = True  # optimizer gives backbone params OPTIM.BACKBONE_LR_MULT
        self.penultimate_active = False
        if train_last_n_blocks >= 0:
            for p in self.backbone.parameters():
                p.requires_grad = False
            trainable = list(self.backbone.blocks)[len(self.backbone.blocks) - train_last_n_blocks:] if train_last_n_blocks else []
            for module in trainable + [self.backbone.norm]:
                for p in module.parameters():
                    p.requires_grad = True

    def forward(self, x):
        z = self.backbone(x)  # normalized CLS token
        logits = self.head(z)
        if self.penultimate_active:
            return z, logits
        return logits


def build_dinov2_classifier(cfg):
    backbone = _load_dinov2_backbone(cfg, cfg.MODEL.TYPE)
    return DinoV2Classifier(backbone, cfg.MODEL.NUM_CLASSES,
                            train_last_n_blocks=cfg.MODEL.FINETUNE_LAST_N_BLOCKS)


def is_dinov2(cfg):
    return cfg.MODEL.TYPE.startswith('dinov2_')


def get_model(cfg):
    """Gets the model class specified in the config."""
    err_str = "Model type '{}' not supported"
    assert cfg.MODEL.TYPE in _models.keys(), err_str.format(cfg.MODEL.TYPE)
    return _models[cfg.MODEL.TYPE]


def get_loss_fun(cfg):
    """Gets the loss function class specified in the config."""
    err_str = "Loss function type '{}' not supported"
    assert cfg.MODEL.LOSS_FUN in _loss_funs.keys(), err_str.format(cfg.TRAIN.LOSS)
    return _loss_funs[cfg.MODEL.LOSS_FUN]


def build_model(cfg):
    """Builds the model."""
    if cfg.MODEL.USE_1NN:
        return KNeighborsClassifier(n_neighbors=1)

    elif cfg.MODEL.LINEAR_FROM_FEATURES:
        if cfg.MODEL.FEATURES_DIM > 0:
            num_features = cfg.MODEL.FEATURES_DIM  # set by train_al from the loaded features
        else:
            num_features = 384 if cfg.DATASET.NAME in ['IMAGENET50', 'IMAGENET100', 'IMAGENET200'] else 512
            num_features = 2 if cfg.DATASET.NAME in ['SCENARIO_A', 'HALF_MOON'] else num_features
        use_mlp = cfg.MODEL.USE_MLP
        return FeaturesNet(
            num_features, cfg.MODEL.NUM_CLASSES,
            use_mlp=use_mlp,
            hidden=cfg.MODEL.MLP_HIDDEN,
            dropout=cfg.MODEL.MLP_DROPOUT,
        ).cuda()

    if is_dinov2(cfg):
        return build_dinov2_classifier(cfg).cuda()

    model = get_model(cfg)(num_classes=cfg.MODEL.NUM_CLASSES, use_dropout=True)
    if cfg.DATASET.NAME == 'MNIST':
        model.conv1 =  torch.nn.Conv2d(1, 64, kernel_size=(7, 7), stride=(2, 2), padding=(3, 3), bias=False)
    
    return model.cuda()


def build_loss_fun(cfg):
    """Build the loss function."""
    return get_loss_fun(cfg)()


def register_model(name, ctor):
    """Registers a model dynamically."""
    _models[name] = ctor


def register_loss_fun(name, ctor):
    """Registers a loss function dynamically."""
    _loss_funs[name] = ctor
