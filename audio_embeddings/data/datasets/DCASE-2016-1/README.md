# DCASE 2016 Task 1: TUT Acoustic Scenes 2016, Development (v1.1)

1,170 binaural recordings of 30 s each (44.1 kHz, 24-bit stereo) from 15 acoustic scenes, 78 per scene, with
the official 4-fold cross-validation setup.
Source: Mesaros, Heittola & Virtanen, *TUT Database for Acoustic Scene Classification and Sound Event
Detection*, EUSIPCO 2016.
Download: Zenodo record [45739](https://zenodo.org/records/45739) (11 files, ≈ 8.0 GB).
License: non-commercial academic use under the TUT EULA (`doc/EULA.pdf` after extraction).

Only the **development** set is prepared here; it is the set the `configs/dcase2016_1/` sweeps use. The
separate evaluation set (Zenodo record 165995) is not downloaded.

## Preparation routine

`prepare.py` is the only supported way to fill this folder. It is deterministic and uses only the Python
standard library:

1. downloads every file of the Zenodo record to `downloads/` (2 parallel connections by default, partial
   downloads resume) and checks each file's size and MD5 against the values hard-coded in the script;
2. extracts the zips with `zipfile` (each member's CRC-32 is checked). The release's top-level
   `TUT-acoustic-scenes-2016-development/` folder is removed and the files go to:
   - `audio.1…8.zip` → `audio/<recording>.wav`
   - `meta.zip`, `error.zip` → `metadata/` (`meta.txt`, `error.txt`, `evaluation_setup/`)
   - `doc.zip` → `doc/` (the release's `README.md`, `README.html`, `EULA.pdf`)
3. checks that `meta.txt` lists 1,170 recordings (15 scenes × 78), that `audio/` holds exactly those WAVs,
   and that each WAV is 44.1 kHz 24-bit stereo with 1,323,001 frames (30 s plus one sample, as released);
4. writes **`metadata/dcase2016_task1.csv`** (`recording_id,audio_path,scene,fold`) using
   `prepare_dcase2016_task1_metadata.py`. This step checks that each `foldN_train.txt`/`foldN_test.txt` pair
   splits `meta.txt` into two parts with no overlap, and that every recording is held out in exactly one fold.
   The manifest builder needs this CSV as `--metadata`;
5. writes `.prepared.json` (sources, checksums, counts). Once that file exists, re-running does nothing.
   An interrupted run continues where it stopped: downloads resume, and files already extracted are skipped.

No audio or release metadata is changed. Other files in `metadata/` (for example `dcase2016_custom_meta.csv`)
are left as they are.

From the repository root (`daphna_lab/`). The CLI alias for this dataset is `dcase2016-1`:

```bash
python -I audio_embeddings/data/datasets/DCASE-2016-1/prepare.py    # options: --workers N, --delete-archives
python -m audio_embeddings manifest --dataset dcase2016-1 \
    --root audio_embeddings/data/datasets/DCASE-2016-1 \
    --metadata audio_embeddings/data/datasets/DCASE-2016-1/metadata/dcase2016_task1.csv \
    --output audio_embeddings/data/datasets/DCASE-2016-1/dcase2016_1.jsonl
```

`prepare.py` options:
- `--root DIR`: dataset folder (default: the folder that holds the script)
- `--workers N`: parallel downloads (default: 2)
- `--delete-archives`: remove `downloads/` after success

Run it by path, not with `-m`: the folder name contains a hyphen and `data/datasets/` is not a Python package. `-I` (isolated mode) keeps the downloaded data folders off `sys.path`.

On Windows with the project venv: `.venv-audio\Scripts\python.exe -I audio_embeddings\data\datasets\DCASE-2016-1\prepare.py`.
Disk: ≈ 8 GB of archives plus ≈ 9.3 GB extracted (use `--delete-archives` to free the first part afterwards).

## Resulting layout

```
DCASE-2016-1/
├── README.md, prepare.py, prepare_dcase2016_task1_metadata.py, .prepared.json
├── downloads/                       # the 11 Zenodo files
├── audio/<id>_<start>_<end>.wav     # 1,170 recordings, e.g. a001_0_30.wav
├── metadata/
│   ├── meta.txt                     # audio/<file>.wav <TAB> scene
│   ├── error.txt                    # annotated audio errors (file, onset, offset, "error")
│   ├── evaluation_setup/fold{1-4}_{train,test,evaluate}.txt
│   └── dcase2016_task1.csv          # written by step 4; the manifest's --metadata input
├── doc/                             # README.md/.html and EULA.pdf from the release
└── dcase2016_1.jsonl                # manifest (optional, produced by the command above)
```

## Notes

- Manifest `split` is `fold1` … `fold4`: the official fold in which the recording is in the **test** list.
  To train on fold *k*, use every recording whose split is not `fold{k}`. This gives exactly
  `fold{k}_train.txt`. The folds are split by recording location, so do not reshuffle them.
- `labels` is the scene name (15 classes, multiclass).
- `metadata/error.txt` (added in v1.1) marks 62 segments in 49 recordings with temporary microphone failure or
  mobile-phone interference. The official setup keeps these recordings, and the manifest does too.
- See `docs/dcase2016_1.md` for feature extraction and the AL sweep workflow on this dataset.
