# UrbanSound8K (v1.0.0)

8,732 labeled urban-sound excerpts (≤ 4 s) in 10 classes, pre-split into 10 folds.
Source: Salamon, Jacoby & Bello, *A Dataset and Taxonomy for Urban Sound Research*, ACM MM 2014.
Download: Zenodo record [1203745](https://zenodo.org/records/1203745) (`UrbanSound8K.tar.gz`, 6.02 GB,
MD5 `9aa69802bbf37fb986f71ec1483a196e`). License: CC BY-NC 3.0 (see `UrbanSound8K_README.txt` after extraction).

## Preparation routine

`prepare.py` is the only supported way to fill this folder. It is deterministic and uses only the Python
standard library (Python ≥ 3.10.12 / 3.11.4 / 3.12, for safe `tarfile` filters):

1. downloads the Zenodo archive to `downloads/` (resumes partial downloads) and checks its size and MD5;
2. extracts it with the `tarfile` `"data"` safety filter, **stripping the top-level `UrbanSound8K/` folder**
   so the files sit directly in this folder;
3. checks that all 8,732 rows of `metadata/UrbanSound8K.csv` have their WAV under `audio/fold{N}/`;
4. writes `.prepared.json` (source, checksum, counts). Once that file exists, re-running does nothing.

No audio or metadata is changed: the release is used as published.

From the repository root (`daphna_lab/`):

```bash
python -I audio_embeddings/data/datasets/UrbanSound8K/prepare.py            # add --delete-archives to drop downloads/
python -m audio_embeddings manifest --dataset urbansound8k \
    --root audio_embeddings/data/datasets/UrbanSound8K \
    --output audio_embeddings/data/datasets/UrbanSound8K/urbansound8k.jsonl
```

`prepare.py` options:
- `--root DIR`: dataset folder (default: the folder that holds the script)
- `--delete-archives`: remove `downloads/` after success

Run it by path, not with `-m`: `data/datasets/` is not a Python package. `-I` (isolated mode) keeps the downloaded data folders off `sys.path`.

On Windows with the project venv: `.venv-audio\Scripts\python.exe -I audio_embeddings\data\datasets\UrbanSound8K\prepare.py`.

## Resulting layout

```
UrbanSound8K/
├── README.md, prepare.py, .prepared.json
├── downloads/UrbanSound8K.tar.gz
├── audio/fold1 … fold10/*.wav
├── metadata/UrbanSound8K.csv
├── UrbanSound8K_README.txt, FREESOUNDCREDITS.txt
└── urbansound8k.jsonl              # manifest (optional, produced by the command above)
```

## Notes

- Manifest `split` is `fold1` … `fold10`. The authors require 10-fold cross-validation over these
  official folds; do not reshuffle, because slices from the same source recording (`fsID`) share a fold.
- WAVs have different sample rates, bit depths and channel counts. `audio_io.load_audio` resamples to
  the target rate and mixes down channels, so no conversion is done here.

## Active-learning runs

Use `dataset.name: urbansound8k` in `run-al`. Ready configs are in [configs/urbansound8k/](../../../configs/urbansound8k/): `ssast_smoke.yaml` first, then `base_ssast.yaml`, `base_beats.yaml` or `ssast_al_hps_sweep.yaml`. The registry uses the official folds as leave-one-fold-out and the 10 fixed classes in classID order. See "Datasets supported by run-al" in the [package README](../../../README.md).
