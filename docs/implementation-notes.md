# Implementation notes: what `src/preprocess.py` does

This page describes the pipeline as the script actually implements it, step by step. `docs/preprocessing-pipeline.md` is the design write-up. Where the two differ, this page follows the code.

Input: a folder of raw videos, one subfolder per word class, Colab paths (`/content/drive/MyDrive/raw_videos`). Output: NumPy arrays plus a label map in `/content/drive/MyDrive/Processed_Holistic_Dataset`.

## Configuration

| Constant | Value | Meaning |
| --- | --- | --- |
| `FRAMES_PER_SEQ` | 80 | Frames every clip is resampled to |
| `MIN_SAMPLES_PER_WORD` | 60 | Per-class floor the training partition is augmented up to |
| `N_LANDMARKS` | 54 | 12 pose + 21 left hand + 21 right hand |
| `N_COORDS` | 3 | x, y, z |
| `FEATURE_DIM` | 162 | 54 x 3, one flat vector per frame |
| Split seed | 42 | `np.random.default_rng(42)`, used for the split shuffle and the augmentation |

## Step 1: Video discovery

`discover_videos` walks the root folder. Each subfolder is one word class and its name is the label. Files with `.mp4`, `.mov`, `.MOV` or `.avi` are collected; everything else is ignored.

`_parse_filename` reads the signer id and video number from the name. With the double-underscore convention it takes what follows `__` and splits off the last `_` component; without it, it takes the last two `_` components. Unparseable names give `None` and the file is still processed. The signer id is carried along in the records but is not used later: the split pools all signers.

No file is renamed, merged or deleted here. Whatever the folders contain is what gets processed.

## Step 2: Landmark extraction

MediaPipe's Tasks API, with two separate detectors created once per run:

- `HandLandmarker`, `num_hands=2`, detection/presence/tracking confidence all 0.5, model asset `hand_landmarker.task`
- `PoseLandmarker`, same three confidences at 0.5, model asset `pose_landmarker.task`

Both asset files have to sit in the working directory. Per frame the video is converted BGR to RGB, wrapped as an `mp.Image` in SRGB format, and passed to both detectors.

- Pose: landmarks 11 to 22 of the first detected pose, which is 12 points covering shoulders, elbows, wrists, and the pinky, index and thumb points. Missing pose gives twelve zero triples.
- Hands: each detected hand is assigned to `lh` or `rh` by its handedness label (`Left` / `Right`), 21 points each. Missing hands give zero triples.

The frame vector is `[pose (12x3), left hand (21x3), right hand (21x3)]` flattened to 162 floats. Frames are appended for the whole clip; a clip with no readable frames is skipped and counted as failed.

There is no brightness correction, no contrast enhancement and no confidence flag stored per joint.

## Step 3: Trimming to the signing window

`trim_sign_boundaries` looks at the hand columns only (`landmarks[:, 36:]`). It finds the first and last frames where any hand coordinate is non-zero, keeps those plus a 2-frame buffer on each side, and drops the rest. If no frame has a hand, or if the trimmed clip would be shorter than 5 frames, the untrimmed clip is used.

## Step 4: Shoulder-anchored normalization

`normalize_landmarks` reshapes each frame to 54 landmarks and works frame by frame:

1. `frame[0]` and `frame[1]` are the two shoulder points (pose indices 11 and 12).
2. If either shoulder is all zeros, that frame is left as it is and the loop moves on.
3. Otherwise the shoulder midpoint is subtracted from every point in the frame.
4. All three coordinates are divided by the shoulder width, the Euclidean distance between the two shoulders, when that distance is above 1e-6.

The result is flattened back to 162 per frame. There is no coordinate clipping and no missing-joint imputation: joints the detector missed stay at whatever the anchor subtraction leaves them at.

## Step 5: Resampling to 80 frames

`resample_sequence` interpolates each clip onto 80 evenly spaced points in normalized time with `scipy.interpolate.interp1d`, cubic when the source has 4 frames or more and linear below that. A one-frame clip is tiled to 80. Clips that are already 80 frames pass through unchanged.

## Step 6: Augmentation to a 60-sample floor

`augment_word_samples` tops each class up to 60 training samples. It picks a random existing sample of that class, calls `augment_sequence` on it, and repeats until the class reaches 60. Classes already at 60 or above are left alone. Nothing is generated from validation or test data.

`augment_sequence` applies 2 to 4 transforms, chosen without replacement from six:

| Transform | What it does |
| --- | --- |
| `noise` | Gaussian noise on every coordinate, sigma drawn uniformly from 0.005 to 0.02 |
| `speed` | Resamples to `T * factor` with factor in 0.8 to 1.2, then back to `T` |
| `rotate` | Rotation in the xy plane by a uniform angle in -15 to +15 degrees |
| `scale` | Uniform multiplication of all coordinates by 0.85 to 1.15 |
| `translate` | A single random offset in -0.1 to +0.1 added to x, y and z |
| `dropout` | 1 to 3 random frames replaced by the average of the frames either side of them |

The transforms apply to all 54 landmarks, pose included, and the parameters are random per sample rather than set per class tier.

## Step 7: Extraction loop and checkpointing

`process_all_videos` extracts, trims, normalizes and resamples every discovered video, grouping the sequences by word. Progress is pickled to `extraction_checkpoint.pkl` every 100 videos and at the end, so a rerun skips paths already processed. Failed or unreadable videos are counted and skipped.

## Step 8: Per-class 80/10/10 split

`split_enrolled_signers` works per word class with a fixed seed of 42:

1. Shuffle that class's clips.
2. `n_train = max(1, int(n * 0.8))`, `n_val = max(1, int(n * 0.1))`, `n_test = n - n_train - n_val`.
3. If `n_test` comes out at zero or below and the class has at least 3 clips, one clip moves from train to test.
4. The first `n_train` clips go to train, the next `n_val` to validation, the rest to test.

All signers are pooled; no signer is held out. The consequence of the `max(1, ...)` floors is that very small classes do not reach all three partitions: a class with one clip yields one training clip and nothing else, a class with two yields one training and one validation clip, and classes with three or more reach all three partitions.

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
| `dataset_stats.json` | `n_classes`, `frames`, `feature_dim`, `train_size`, `val_size`, `test_size` |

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

Dependencies: `opencv-python`, `mediapipe` (Tasks API), `numpy`, `scipy`, `scikit-learn`, `tqdm`. The two `.task` model files must be in the working directory. Edit `RAW_VIDEO_ROOT` and `OUTPUT_DIR`, then run the file; `run_pipeline()` does discovery, extraction, split, augmentation and export in one go.
