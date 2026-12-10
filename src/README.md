# src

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

This repo currently holds the Arabic side. The English (ASL Citizen) preprocessing is not here yet.
