# FSD50K (v1.0)

51,197 Freesound clips (0.3–30 s, 44.1 kHz mono), multi-label with 200 AudioSet-ontology classes.
Source: Fonseca et al., *FSD50K: An Open Dataset of Human-Labeled Sound Events*, IEEE/ACM TASLP 2022.
Download: Zenodo record [4060432](https://zenodo.org/records/4060432) (11 files, ≈ 30.7 GB).
License: each clip has its own Creative Commons license (in `FSD50K.metadata/*_clips_info_FSD50K.json`, kept
in the manifest's `license` field); the dataset as a whole is CC BY 4.0.

## Preparation routine

`prepare.py` is the only supported way to fill this folder. It is deterministic and uses only the Python
standard library:

1. downloads every file of the Zenodo record to `downloads/` (2 parallel connections by default, partial
   downloads resume) and checks each file's size and MD5 against the values hard-coded in the script;
2. extracts `FSD50K.ground_truth.zip`, `FSD50K.metadata.zip` and `FSD50K.doc.zip` with `zipfile`;
3. extracts the **split** audio archives (`FSD50K.dev_audio.z01…z05 + .zip`, `FSD50K.eval_audio.z01 + .zip`).
   Python's `zipfile` cannot open split archives, so the script has a small multi-volume reader: it reads
   the volumes in order as one byte stream and checks every file's CRC-32 and size. The result is the same
   as `zip -s 0 FSD50K.dev_audio.zip --out unsplit.zip && unzip unsplit.zip`;
4. checks that every clip in `ground_truth/dev.csv` (40,966) and `eval.csv` (10,231) has its WAV;
5. writes `.prepared.json` (sources, checksums, counts). Once that file exists, re-running does nothing.
   An interrupted run continues where it stopped: downloads resume, and finished archives are skipped.

No audio or metadata is changed. The folders keep the release names (`FSD50K.dev_audio`, …), which the
manifest builder recognizes.

From the repository root (`daphna_lab/`):

```bash
python -I audio_embeddings/data/datasets/FSD50K/prepare.py         # options: --workers N, --delete-archives
python -m audio_embeddings manifest --dataset fsd50k \
    --root audio_embeddings/data/datasets/FSD50K \
    --output audio_embeddings/data/datasets/FSD50K/fsd50k.jsonl
```

`prepare.py` options:
- `--root DIR`: dataset folder (default: the folder that holds the script)
- `--workers N`: parallel downloads (default: 2)
- `--delete-archives`: remove `downloads/` after success

Run it by path, not with `-m`: `data/datasets/` is not a Python package. `-I` (isolated mode) keeps the downloaded data folders off `sys.path`.

On Windows with the project venv: `.venv-audio\Scripts\python.exe -I audio_embeddings\data\datasets\FSD50K\prepare.py`.
Disk: ≈ 31 GB of archives plus ≈ 34 GB extracted (use `--delete-archives` to free the first part afterwards).

## Resulting layout

```
FSD50K/
├── README.md, prepare.py, .prepared.json
├── downloads/                 # the 11 Zenodo files
├── FSD50K.dev_audio/*.wav     # 40,966 clips
├── FSD50K.eval_audio/*.wav    # 10,231 clips
├── FSD50K.ground_truth/       # dev.csv (fname,labels,mids,split), eval.csv, vocabulary.csv
├── FSD50K.metadata/           # clip info / licenses, pp_pnp ratings, collection info
├── FSD50K.doc/                # README, LICENSE
└── fsd50k.jsonl               # manifest (optional, produced by the command above)
```

## Notes

- Manifest `split`: `train` / `val` come from the official `split` column of `dev.csv`; `eval.csv` rows
  are `evaluation`. Keep `evaluation` held out.
- `labels` is the list of label names, which includes ancestors in the AudioSet hierarchy as released;
  `mids` holds the matching ontology IDs.

## Active-learning runs

Use `dataset.name: fsd50k` in `run-al`. Ready configs are in [configs/fsd50k/](../../../configs/fsd50k/): `ssast_smoke.yaml` first, then `base_ssast.yaml`, `base_beats.yaml` or `ssast_al_hps_sweep.yaml`. The task is multi-label with the 200 classes of `FSD50K.ground_truth/vocabulary.csv`, which is found next to the audio or set with `dataset.vocabulary_file`. `train` is the AL pool, `val` tunes the per-class thresholds, and `evaluation` is held out. See "Datasets supported by run-al" and "Large pools" in the [package README](../../../README.md).
