# Implementation notes: what `src/preprocess.py` does

This page describes the pipeline as the script implements it, step by step. `docs/preprocessing-pipeline.md` is the design write-up. Where the two differ, this page follows the code.

Input: a folder of raw videos, one subfolder per word class. Output: NumPy arrays plus a label map. Both are command-line options, and the defaults are `raw_videos/` and `processed_dataset/` in the current directory.

## Changes from the original Colab script

The script started as a Colab notebook. These are the changes made to it since, split into the harness work needed to run it anywhere and the fixes made after the training runs.

### Harness changes

1. The hard-coded `/content/drive` paths are gone. They are argparse options now: `--raw-videos`, `--output-dir`, `--frames`, `--min-samples-per-word`, with defaults that work on a normal machine (`raw_videos/` and `processed_dataset/` in the current directory, 80 frames, 60 samples per class).
2. Creating the output directory and computing the checkpoint path moved out of module import time into `run_pipeline()`, so importing the file writes nothing.
3. `FRAMES_PER_SEQ` and `MIN_SAMPLES_PER_WORD` are still the defaults, but they are read through `CONFIG` so the CLI can override them. `resample_sequence()` now defaults `target_len` to None and reads `CONFIG["frames"]`.
4. The two MediaPipe `.task` files used to be expected in the working directory. They are downloaded into `models/` on first run if missing, from Google's published MediaPipe model storage (URLs in `MODEL_URLS`).
5. The "No videos found" error now names `--raw-videos` instead of a Colab shortcut.
6. `requirements.txt` added alongside the script.

### Post-run fixes

These came after the training runs whose numbers the README quotes, so 85.35% Top-1 and 92.32% Top-5 were measured with the original pipeline, not with the current script.

7. Mixed coordinate scales. Frames where a shoulder is missing used to stay in raw image coordinates while the rest of the clip was in shoulder-width units. Such frames now take the nearest valid anchor and scale (forward fill, then backward fill), and a clip with no valid anchor at all is skipped and counted.
8. The checkpoint ignored configuration and corpus changes. It now stores the extraction settings and a digest of the input file list, and refuses to resume when either differs, naming `--no-resume` and a fresh `--output-dir`.
9. Two hand detections with the same handedness used to overwrite each other. The higher-confidence one now wins.
10. A class with a single source clip used to become 60 copies of it. There is now an optional cap on augmented copies per source clip (`--max-copies-per-clip`). It is off by default (0 = unlimited), so the default behaviour and the training set sizes are the same as before; with a cap set, the classes where it binds are logged and written into `dataset_stats.json`.
11. The "translate" transform shifted the shoulder anchor after normalization, so it was removed from the pool. The remaining transforms are unchanged.
12. The "dropout" transform replaced frames in place, so adjacent picks could read an already-replaced neighbour. It now reads from a snapshot.
13. Filenames with no readable signer id were included silently. They now warn once per file and are counted in `dataset_stats.json`.

Unchanged on purpose: the small-class split rule. A class with one or two clips cannot fill three partitions, so it lands in train (and validation) only. That is intentional and documented rather than fixed.

## Configuration

| Constant | Default | Meaning |
| --- | --- | --- |
| `--frames` | 80 | Frames every clip is resampled to |
| `--min-samples-per-word` | 60 | Per-class floor the training partition is augmented up to |
| `--max-copies-per-clip` | 0 | Cap on how many augmented copies one source clip may contribute; 0 means unlimited |
| `--no-resume` | off | Ignore and overwrite any checkpoint in the output directory |
| `N_LANDMARKS` | 54 | 12 pose + 21 left hand + 21 right hand |
| `N_COORDS` | 3 | x, y, z |
| `FEATURE_DIM` | 162 | 54 x 3, one flat vector per frame |
| Split seed | 42 | `np.random.default_rng(42)`, used for the split shuffle and the augmentation |

## Step 1: Video discovery

`discover_videos` walks the root folder. Each subfolder is one word class and its name is the label. Files with `.mp4`, `.mov`, `.MOV` or `.avi` are collected; everything else is ignored.

`_parse_filename` reads the signer id and video number from the name. With the double-underscore convention it takes what follows `__` and splits off the last `_` component; without it, it takes the last two `_` components. A name it cannot parse is still processed, but it prints a warning once and is listed in `dataset_stats.json` under `files_without_signer_id`. The signer id is carried along in the records and is not used later: the split pools all signers.

No file is renamed, merged or deleted here. Whatever the folders contain is what gets processed.

## Step 2: Landmark extraction

MediaPipe's Tasks API, with two separate detectors created once per run:

- `HandLandmarker`, `num_hands=2`, detection/presence/tracking confidence all 0.5, model asset `hand_landmarker.task`
- `PoseLandmarker`, same three confidences at 0.5, model asset `pose_landmarker.task`

Both assets live in `models/` and are downloaded on first run if missing. Per frame the video is converted BGR to RGB, wrapped as an `mp.Image` in SRGB format, and passed to both detectors.

- Pose: landmarks 11 to 22 of the first detected pose, which is 12 points covering shoulders, elbows, wrists, and the pinky, index and thumb points. Missing pose gives twelve zero triples.
- Hands: each detected hand is assigned to `lh` or `rh` by its handedness label (`Left` / `Right`), 21 points each. If two detections carry the same label, the higher-confidence one is kept. Missing hands give zero triples.

The frame vector is `[pose (12x3), left hand (21x3), right hand (21x3)]` flattened to 162 floats. Frames are appended for the whole clip; a clip with no readable frames is skipped and counted as failed.

There is no brightness correction, no contrast enhancement and no confidence flag stored per joint.

## Step 3: Trimming to the signing window

`trim_sign_boundaries` looks at the hand columns only (`landmarks[:, 36:]`). It finds the first and last frames where any hand coordinate is non-zero, keeps those plus a 2-frame buffer on each side, and drops the rest. If no frame has a hand, or if the trimmed clip would be shorter than 5 frames, the untrimmed clip is used.

## Step 4: Shoulder-anchored normalization

`normalize_landmarks` reshapes each frame to 54 landmarks and works frame by frame:

1. `frame[0]` and `frame[1]` are the two shoulder points (pose indices 11 and 12).
2. If both shoulders were detected, that frame's anchor is their midpoint and its scale is the Euclidean distance between them.
3. A frame without both shoulders takes the nearest valid anchor and scale: the previous one if there is one, otherwise the next one.
4. Every frame is then centred on its anchor and divided by its scale, all three coordinates included.
5. Frames that still have no anchor, because no frame in the clip had both shoulders, are dropped. A clip where that removes everything is skipped and counted separately from unreadable files.

The output is therefore in one consistent unit throughout the clip. There is no coordinate clipping and no missing-joint imputation: joints the detector missed keep their position relative to the anchor.

## Step 5: Resampling to 80 frames

`resample_sequence` interpolates each clip onto the configured frame count, 80 by default, using `scipy.interpolate.interp1d` over normalized time, cubic when the source has 4 frames or more and linear below that. A one-frame clip is tiled. Clips already at the target length pass through unchanged.

## Step 6: Augmentation to a per-class floor

`augment_word_samples` tops each class up to the configured floor, 60 by default. It picks a source clip, calls `augment_sequence` on it, and repeats until the class reaches the floor. By default there is no limit on how many copies one clip may contribute, which is what the original pipeline did: a class with a single clip in the training split is filled out with 60 variants of that clip. `--max-copies-per-clip N` adds a limit. With it, clips already at the cap are skipped and the loop stops when every clip is capped, so a thin class lands short of the floor; those classes are printed during the run and listed in `dataset_stats.json` under `classes_hitting_augmentation_cap`. Classes already at the floor are left alone, and nothing is generated from validation or test data.

`augment_sequence` applies 2 to 4 transforms, chosen without replacement from five:

| Transform | What it does |
| --- | --- |
| `noise` | Gaussian noise on every coordinate, sigma drawn uniformly from 0.005 to 0.02 |
| `speed` | Resamples to `T * factor` with factor in 0.8 to 1.2, then back to `T` |
| `rotate` | Rotation in the xy plane by a uniform angle in -15 to +15 degrees |
| `scale` | Uniform multiplication of all coordinates by 0.85 to 1.15 |
| `dropout` | 1 to 3 random frames replaced by the average of their neighbours, read from a snapshot of the clip so adjacent picks do not chain |

The transforms apply to all 54 landmarks, pose included, and the parameters are random per sample rather than set per class tier. There is no translation transform: an offset applied after normalization moves the shoulder anchor off the origin, which is the one thing the normalization exists to prevent.

## Step 7: Extraction loop and checkpointing

`process_all_videos` extracts, trims, normalizes and resamples every discovered video, grouping the sequences by word. Progress is pickled to `extraction_checkpoint.pkl` in the output directory every 100 videos and at the end, so a rerun skips paths already processed.

The checkpoint stores the extraction settings and a SHA-256 digest of the input file list next to the samples. On a rerun, if either differs from the current run, the script stops with a message naming `--no-resume` and a fresh `--output-dir` rather than silently mixing old and new data. `--no-resume` ignores the checkpoint and overwrites it.

## Step 8: Per-class 80/10/10 split

`split_enrolled_signers` works per word class with a fixed seed of 42:

1. Shuffle that class's clips.
2. `n_train = max(1, int(n * 0.8))`, `n_val = max(1, int(n * 0.1))`, `n_test = n - n_train - n_val`.
3. If `n_test` comes out at zero or below and the class has at least 3 clips, one clip moves from train to test.
4. The first `n_train` clips go to train, the next `n_val` to validation, the rest to test.

All signers are pooled; no signer is held out. The consequence of the `max(1, ...)` floors is that very small classes do not reach all three partitions: a class with one clip yields one training clip and nothing else, a class with two yields one training and one validation clip, and classes with three or more reach all three partitions. This is intentional, not a defect, and it is why the training run reports 407 of 408 classes in test.

The split happens before any augmentation.

## Step 9: Encoding and export

`encode_and_save` fits a `LabelEncoder` on the labels of all three partitions together, saves the arrays and two JSON files:

| File | Contents |
| --- | --- |
| `train_X.npy` | `(N_train, 80, 162)` float32 |
| `train_y.npy` | `(N_train,)` int64 |
| `val_X.npy`, `val_y.npy` | `(N_val, 80, 162)`, `(N_val,)` |
| `test_X.npy`, `test_y.npy` | `(N_test, 80, 162)`, `(N_test,)` |
| `label_map.json` | index to class name, from `LabelEncoder.classes_` |
| `dataset_stats.json` | class count, frame count, feature dimension, partition sizes, the augmentation settings, `files_without_signer_id`, `classes_hitting_augmentation_cap` |

## What the script does not do

- no CLAHE or any frame-level brightness correction
- no detection flag per joint, and no imputation for joints the detectors missed
- no velocity or dynamic channels; each frame is 162 raw coordinates
- no coordinate clipping after normalization
- no quality filter on detection rates
- no class weights
- no class tiering, and no horizontal flip
- no folder merging, filename repair or duplicate deletion before extraction
- no leakage check between partitions
- no per-class or pipeline report beyond `dataset_stats.json`

## Running it

```bash
pip install -r requirements.txt
python src/preprocess.py --raw-videos /path/to/raw_videos --output-dir processed_dataset
```

Dependencies: `opencv-python`, `mediapipe` (Tasks API), `numpy`, `scipy`, `scikit-learn`, `tqdm`. The two `.task` model files are downloaded into `models/` on first run. `run_pipeline()` does discovery, extraction, split, augmentation and export in one go.
