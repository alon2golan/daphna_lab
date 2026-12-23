# DR: DINOv2 linear probe and fine-tuning on CIFAR-10/100

Status: implemented, CPU-verified; GPU smoke run pending (2026-12-22).

## Goal

Run `deep_al/tools/train_al.py` on CIFAR10 and CIFAR100 with a DINOv2 backbone in two adaptation modes, for these acquisition methods:

| Method | `--al` value |
|---|---|
| MaxHerding | `maxherding` |
| ProbCover | `probcover` |
| TypiClust | `typiclust_rp` |
| Uncertainty (least confidence) | `uncertainty` |
| CoreSet | `coreset` |
| Margin | `margin` |
| Max-entropy | `entropy` |

| Mode | `--eval_model_type` | Config | What is trained |
|---|---|---|---|
| Linear probe | `from_features` | `configs/cifar{10,100}/al/DINOV2_LINEAR.yaml` | a linear head on frozen DINOv2 features |
| Fine-tuning | `finetune` | `configs/cifar{10,100}/al/DINOV2_FINETUNE.yaml` | the DINOv2 backbone plus a linear head, end to end, at 224 px |

## What existed before

All seven methods and the `from_features` linear probe were already in `deep_al`. Three gaps blocked this setup:

1. No DINOv2 features for CIFAR. `DATASET_FEATURES_DICT` had only SimCLR files for CIFAR.
2. `FeaturesNet` hard-coded its input size (512, or 384 for ImageNet) and had no `penultimate_active`, so `coreset` crashed in `from_features` mode.
3. No pretrained backbone could be fine-tuned: `from_images` trains a ResNet18 from scratch on 32×32 images.

## Design

- **Geometric methods always select on frozen DINOv2 features, in both modes.** This covers probcover, maxherding and typiclust, plus the automatic ProbCover delta. They read `load_features(..., features_tag='dinov2')`, as in the original TypiClust and ProbCover setups, and selection stays the same across modes.
- **The uncertainty methods and coreset use the model being trained.** That model is the linear head in linear-probe mode and the fine-tuned ViT in fine-tune mode. In linear-probe mode, coreset's embedding is the input feature, so k-center runs in DINOv2 space.
- **Every AL round restarts from the pretrained DINOv2 weights** (`ACTIVE_LEARNING.FINE_TUNE: False`, the existing restart-from-`model_init_state` path).
- **Existing runs reproduce.** Every new branch is gated on `MODEL.TYPE` starting with `dinov2_`, or on new config keys whose defaults keep the old behavior.

## Changes

| File | Change |
|---|---|
| `tools/extract_dinov2_features.py` (new) | Extracts the CLS token (`x_norm_clstoken`) for the train and test splits, in torchvision index order. Images are resized to 224 (bicubic) with ImageNet normalization. Writes `<out>/<dataset>_<tag>/{train,test}_features.npy`, the labels and `meta.json`. |
| `pycls/datasets/utils/features.py` | `load_features` resolves CIFAR tags starting with `dinov2` to `$DEEP_AL_DINOV2_DIR/<dataset>_<tag>/`. It raises a clear `KeyError` when the variable is unset. Existing dictionary keys take precedence. |
| `pycls/core/builders.py` | `FeaturesNet` gains `penultimate_active`, which makes `forward` return `(embedding, logits)`; this fixes coreset in every `from_features` run. Its input size comes from `MODEL.FEATURES_DIM` when that is set. New `DinoV2Classifier` (hub backbone + linear head, same penultimate contract, optional freezing). Hub backbones are loaded once per process and deep-copied. |
| `pycls/core/config.py` | New keys: `MODEL.FEATURES_DIM` (0 = legacy default), `MODEL.DINOV2_REPO`, `MODEL.FINETUNE_LAST_N_BLOCKS` (-1 = whole backbone), `OPTIM.BACKBONE_LR_MULT` (0.1). New `eval_model_type` alias: `finetune`. |
| `pycls/core/optimizer.py` | Models that set `pretrained_backbone` get two parameter groups: backbone at `BASE_LR * BACKBONE_LR_MULT`, head at `BASE_LR`. `set_lr` multiplies by each group's `lr_mult`; the default is 1, so other models are unchanged. |
| `pycls/datasets/data.py` | When `MODEL.TYPE` is DINOv2 on CIFAR: train ops are RandomResizedCrop(224, scale 0.5–1) + hflip; eval ops are Resize(224). ImageNet statistics in both. |
| `tools/train_al.py` | Sets `MODEL.FEATURES_DIM` from the loaded feature matrix (384 for ViT-S/14, 768 for ViT-B/14). |
| `configs/cifar{10,100}/al/DINOV2_{LINEAR,FINETUNE}.yaml` (new) | The linear probe keeps the `RESNET18.yaml` optimizer, for comparability with the SimCLR `from_features` runs. Fine-tune: SGD, head LR 0.01, backbone ×0.1, 30 epochs, 2 warm-up epochs, batch 64. |

Defaults that were left open: ViT-S/14 (`dinov2_vits14`, tag `dinov2`), with the whole backbone fine-tuned. For ViT-B/14, extract with `--model dinov2_vitb14` (tag `dinov2_vitb14`) and set `MODEL.TYPE: dinov2_vitb14`. To make uncertainty scoring and training cheaper, set `MODEL.FINETUNE_LAST_N_BLOCKS` to, for example, 2.

## Usage

```bash
# 1. Once per dataset, on a GPU node. Downloads the hub repo and weights into ~/.cache/torch/hub.
python -m deep_al.tools.extract_dinov2_features --dataset CIFAR10  --data-root ./data --out-dir <bank>
python -m deep_al.tools.extract_dinov2_features --dataset CIFAR100 --data-root ./data --out-dir <bank>
export DEEP_AL_DINOV2_DIR=<bank>

# 2. AL runs (from deep_al/tools, as in USAGE.md)
python train_al.py --cfg ../configs/cifar10/al/DINOV2_LINEAR.yaml   --eval_model_type from_features \
    --features_tag dinov2 --al probcover --budget 10 --exp-name dinov2_lp
python train_al.py --cfg ../configs/cifar10/al/DINOV2_FINETUNE.yaml --eval_model_type finetune \
    --features_tag dinov2 --al margin --budget 10 --exp-name dinov2_ft
```

**Compute nodes without internet:** load the model once on a node that has internet. This fills `~/.cache/torch/hub`, and later loads reuse the cache. Alternatively, point `MODEL.DINOV2_REPO` (and `--repo` for the extractor) at a local clone of `facebookresearch/dinov2`. The weights still come from the hub checkpoint cache.

**Fine-tuning cost:** the uncertainty methods and coreset score the whole unlabeled pool (about 45k images) at 224 px every round. With ViT-S/14 that is one forward pass per round. With ViT-B/14, expect roughly 3× that.

## Verification

Done on CPU, with a scratch environment on top of `.venv-audio`:
- Both configs load for both datasets with the right type, mode and class count.
- `FeaturesNet` and `DinoV2Classifier` follow the penultimate contract.
- Optimizer groups and per-group learning rates survive `set_lr` and a state-dict round trip. Freezing to the last N blocks works.
- The DINOv2 transforms output 3×224×224. The ResNet18 CIFAR transforms are unchanged.
- The real `dinov2_vits14` from torch.hub has `embed_dim` 384 and 12 blocks, and its output equals `forward_features()['x_norm_clstoken']`.
- The extractor runs end to end on a tiny dataset, and `load_features` reads its output back L2-normalized.

Pending (needs a GPU, faiss and the CIFAR data):
- [ ] Extract CIFAR-10 and CIFAR-100. Check shapes 50000×384 and 10000×384. A kNN probe on CIFAR-10 should reach about 95% or more.
- [ ] `--debug` smoke run: 7 methods × 2 modes, `--max_iter 2`, on CIFAR-10.
- [ ] Rerun one existing `RESNET18` SimCLR `from_features` job and confirm its numbers are unchanged.

## Training recipe, revision 2 (2026-12-23)

The budget schedule is 1 to 10 labels per class: CIFAR-10 runs 10→100 in steps of 10, CIFAR-100 runs 100→1000 in steps of 100. Training is 25 epochs, with no warm start.

- **Minimum steps per epoch.** At these budgets the loader only padded the labeled set to a single batch, so 25 epochs meant 25 steps. `TRAIN.MIN_STEPS_PER_EPOCH: 10` repeats the labeled set to fill at least 10 batches, giving 250 or more steps. The default of 1 keeps the old behavior.
- **Linear probe:** AdamW, lr 1e-2, wd 1e-4, cosine, batch 100, L2-normalized CLS features. CPU sweep on the real features, test accuracy (SGD lr 0.025 for 25 steps → AdamW lr 1e-2 for 250 steps):

  | Dataset | Labels | SGD 0.025, 25 steps | AdamW 1e-2, 250 steps |
  |---|---|---|---|
  | CIFAR-10 | 10 | 10.2 | 42.9 |
  | CIFAR-10 | 100 | 23.1 | 92.7 |
  | CIFAR-100 | 100 | 2.2 | 30.3 |
  | CIFAR-100 | 1000 | 2.3 | 72.3 |

  DINOv2's own protocol trains a linear layer with SGD on raw features, with an lr grid search. AdamW at one fixed lr matches its accuracy without the grid.
- **Fine-tune:** the DeiT/BEiT-style ViT recipe that DINOv2 fine-tuning follows. AdamW, wd 0.05, layer-wise lr decay 0.75: head 3e-3, last block 1e-4, patch embedding about 3e-6. Cosine schedule with 3 warm-up epochs, batch 32, RandomResizedCrop(224) + flip. Not used: mixup/cutmix, RandAugment and drop-path, which add little at 10–1000 labels.
- **ProbCover/MaxHerding delta:** chosen by the existing `select_delta` rule. Fine-tuning counts as a classifier on raw images (knee point), as `from_images` already does; the linear probe uses the representation-space rule (inflection point).
