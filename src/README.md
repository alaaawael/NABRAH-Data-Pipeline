# src

Two scripts, one per dataset.

`preprocess.py` is the Egyptian Arabic Sign Language pipeline, end to end: video discovery, MediaPipe extraction, trimming, normalization, resampling, augmentation, the per-class 80/10/10 split, and export. It runs from the command line, with no Colab paths to edit.

| Function | Stage |
| --- | --- |
| `discover_videos`, `_parse_filename` | Walk the word folders and read signer and clip numbers from filenames |
| `LandmarkExtractor` | MediaPipe Tasks API extraction, 12 pose + 21 + 21 hand points per frame |
| `trim_sign_boundaries` | Cut to the window where hands are detected, plus a small buffer |
| `normalize_landmarks` | Shoulder-midpoint anchor, shoulder-width scale, anchor carried across frames with a missed shoulder |
| `resample_sequence` | Interpolate every clip to the configured frame count |
| `augment_sequence`, `augment_word_samples` | Random transforms up to the per-class floor; optional cap on copies per source clip, off by default |
| `split_enrolled_signers` | Per-class 80/10/10 split, seed 42, before augmentation |
| `encode_and_save` | Write the `.npy` arrays, `label_map.json` and `dataset_stats.json` |

```bash
python src/preprocess.py --raw-videos /path/to/raw_videos --output-dir processed_dataset
```

Options: `--frames`, `--min-samples-per-word`, `--max-copies-per-clip` (0, the default, means unlimited), `--no-resume`. The two MediaPipe `.task` model files are downloaded into `models/` on first run.

[docs/implementation-notes.md](../docs/implementation-notes.md) describes each step against the code, and what the script does not do. [docs/preprocessing-pipeline.md](../docs/preprocessing-pipeline.md) is the design write-up behind it.

This repo holds both sides. The English (ASL Citizen) preprocessing is `preprocess_asl.py`.

## `preprocess_asl.py`

It reads ASL Citizen's own `train.csv`, `val.csv` and `test.csv` and writes one chunk set per split. No splitting and no augmentation: the dataset's published partition is used as it stands.

| Function | Stage |
| --- | --- |
| `ASLPreprocessor.extract` | Uniform frame sampling, MediaPipe Holistic extraction, 33 pose + 21 + 21 hand + 40 lip landmarks per frame |
| `ASLPreprocessor.process` | Interpolate missed detections, centre on the nose, scale by shoulder width, pad or crop to 64 frames, transpose to `(C, T, V)` |
| `save_chunk` | Write an `.npz` chunk holding `x`, `y` and `video_ids` |
| `run_pipeline` | Read the three CSVs, build `label_map.json`, write chunks per split |

```bash
pip install -r requirements-asl.txt
python src/preprocess_asl.py --dataset-root /path/to/ASL_Citizen --output-dir processed_asl
```

Options: `--dataset-root`, `--videos-dir`, `--splits-dir`, `--output-dir`, `--frames` (64), `--chunk-size` (256), `--save-dtype` (float32). The script needs MediaPipe's legacy Solutions API, which current releases removed, so install from `requirements-asl.txt` rather than `requirements.txt`; on a newer MediaPipe it stops with a message saying so.

[docs/implementation-notes.md](../docs/implementation-notes.md#the-english-script-srcpreprocess_aslpy) describes the English script against the code.

## `demo_skeleton.py`

Runs the same extraction, normalization and resampling as `preprocess.py` on one clip and writes a three-panel PNG with the 54 landmarks over the first, middle and last frame. It imports the real functions, so what it draws is what the pipeline sees.

```bash
python src/demo_skeleton.py --video path/to/clip.mp4 --out skeleton.png
```

It prints the frame count, how many frames had a hand detected, and the tensor shape the pipeline produces for that clip.
