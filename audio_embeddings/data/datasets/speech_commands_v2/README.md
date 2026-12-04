# Speech Commands v2 (v0.02)

105,829 one-second, 16 kHz utterances of 35 words from 2,618 speakers, plus background-noise recordings.
Source: Warden, *Speech Commands: A Dataset for Limited-Vocabulary Speech Recognition*, arXiv:1804.03209.
Download: `http://download.tensorflow.org/data/speech_commands_v0.02.tar.gz` (2.43 GB,
MD5 `6b74f3901214cb2c2934e98196829835`, as published by the storage server). License: CC BY 4.0.

## Preparation routine

`prepare.py` is the only supported way to fill this folder. It is deterministic and uses only the Python
standard library (Python ≥ 3.10.12 / 3.11.4 / 3.12, for safe `tarfile` filters):

1. downloads the archive to `downloads/` (resumes partial downloads) and checks its size and MD5;
2. extracts it with the `tarfile` `"data"` safety filter into **`speech_commands_v0.02/`**. The archive has
   no top-level folder and includes its own `README.md`/`LICENSE`, so it gets a subfolder of its own;
3. checks for exactly 35 keyword folders and 105,829 utterances, and that every entry in
   `validation_list.txt` and `testing_list.txt` exists;
4. writes `.prepared.json` (source, checksum, class list, split counts). Once that file exists,
   re-running does nothing.

No audio or list file is changed. `_background_noise_/` is kept as released; the manifest builder skips
folders whose names start with `_`.

From the repository root (`daphna_lab/`). The manifest `--root` is the **subfolder**, and the CLI alias
for this dataset is `ks2`:

```bash
python -I audio_embeddings/data/datasets/speech_commands_v2/prepare.py      # add --delete-archives to drop downloads/
python -m audio_embeddings manifest --dataset ks2 \
    --root audio_embeddings/data/datasets/speech_commands_v2/speech_commands_v0.02 \
    --output audio_embeddings/data/datasets/speech_commands_v2/speech_commands_v2.jsonl
```

`prepare.py` options:
- `--root DIR`: dataset folder (default: the folder that holds the script); the data goes into `DIR/speech_commands_v0.02/`
- `--delete-archives`: remove `downloads/` after success

Run it by path, not with `-m`: `data/datasets/` is not a Python package. `-I` (isolated mode) keeps the downloaded data folders off `sys.path`.

On Windows with the project venv: `.venv-audio\Scripts\python.exe -I audio_embeddings\data\datasets\speech_commands_v2\prepare.py`.

## Resulting layout

```
speech_commands_v2/
├── README.md, prepare.py, .prepared.json
├── downloads/speech_commands_v0.02.tar.gz
├── speech_commands_v0.02/          # <- manifest --root
│   ├── <word>/<speaker>_nohash_<n>.wav   (35 word folders)
│   ├── _background_noise_/
│   ├── validation_list.txt, testing_list.txt
│   └── README.md, LICENSE
└── speech_commands_v2.jsonl        # manifest (optional, produced by the command above)
```

## Notes

- Manifest `split` follows the official lists: files in `validation_list.txt` are `validation`, files in
  `testing_list.txt` are `test`, and all others are `train`. The lists are hash-based, so each speaker
  falls in exactly one split.
- `labels` is the native word (35 classes, the SSAST/AST "v2-35" setting). No synthetic "silence" or
  "unknown" samples are created.

## Active-learning runs

Use `dataset.name: speech_commands_v2` (alias `ks2`) in `run-al`. Ready configs are in [configs/speech_commands_v2/](../../../configs/speech_commands_v2/): `ssast_smoke.yaml` first, then `base_ssast.yaml`, `base_beats.yaml` or `ssast_al_hps_sweep.yaml`. `train` is the AL pool, `validation` the development split and `test` the held-out split, with 35 fixed classes. The pool has about 85k rows, so read "Large pools" in the [package README](../../../README.md) for `acquisition.block_size` and `kernel_memory_gb`.

The SSAST configs use the SSAST paper's Speech Commands frontend: 1-second clips, 128 fbank frames, time stride 1, Speech Commands normalization statistics and DC removal (see "SSAST frontend per dataset" in the package README). BEATs uses 1-second windows. Build the feature cache with the same `preprocessing:` block, for example `extract-array --preprocessing-config audio_embeddings/configs/speech_commands_v2/base_ssast.yaml ...`. Otherwise `run-al` rejects the cache at `preprocessing_id`.
