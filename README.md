Two sign-language preprocessing pipelines in Python: raw video in, MediaPipe landmarks out, shaped for the team's classifiers, one for Egyptian Arabic Sign Language and one for ASL Citizen.
Both run from the command line, come with a pytest suite, and one command draws the extracted skeleton over a clip.

# NABRAH: Data Preprocessing Pipeline

![Python](https://img.shields.io/badge/python-3.10-3776ab) ![MediaPipe](https://img.shields.io/badge/MediaPipe-Tasks%20API%20%2B%20Solutions-0097a7) ![models](https://img.shields.io/badge/models-PyTorch-ee4c2c) ![License](https://img.shields.io/badge/License-MIT-2ea44f)

The data pipeline behind the sign language recognition modules of NABRAH, a graduation project built by a team of seven.

## My role

I am **Alaa Wael**, one of the seven. I built the **data pipeline** for both recognition modules: the English one on the public ASL Citizen dataset, and the Arabic one on an Egyptian Arabic Sign Language (EgySL) dataset the team recorded from scratch.

Concretely, that is:

- auditing the raw EgySL corpus (73 file-level problems, fixed before a single frame was processed)
- skeleton extraction with MediaPipe on both datasets: 54 landmarks per frame for EgySL (pose plus both hands), 115 for ASL Citizen (pose, both hands and lips)
- normalization on both sides, and on the EgySL side also trimming to the signing window and resampling to a fixed 80 frames
- per-class stratified splitting and augmentation up to a fixed floor per class, for EgySL
- exporting the tensors and the label map the classifiers train on

Not my part: the Flutter app, the backend, the model architectures (CTR-GCN for ASL, Transformer + BiLSTM for EgySL), the NLP translation, speech-to-text, voice cloning and the avatar. Those are my teammates' work. The finished application lives at [github.com/Ranimyassaf/Sign-Language-Translator](https://github.com/Ranimyassaf/Sign-Language-Translator).

## What NABRAH is

NABRAH (نبرة, "tone of voice") is a mobile platform for two-way communication between deaf and hearing people. It recognises isolated signs in American Sign Language and in Egyptian Arabic Sign Language, translates between sign gloss and natural language, transcribes speech to text, and renders text back as a 3D avatar animation. The people it is built for have no voice, but each of them still has a nabra: a tone that sets them apart as themselves.

The Arabic corpus is not studio footage. The people in the videos are the Deaf and hard-of-hearing signers who recorded the corpus themselves, filming on phone front cameras in ordinary rooms, so the clips carry the quality of the setting they were made in: whatever light the room had, moving backgrounds, and often one hand rather than two. That origin is the reason the rest of the pipeline looks the way it does. Clips are trimmed to the signing instead of used as raw phone video. The shoulder, not the frame edge, is the anchor, so distance from the camera and where the signer stands stop mattering. Frames are resampled to a fixed 80, so a 0.5 s sign and a 4.1 s sign become the same shape. Rare words are augmented, because a corpus collected by its own community, by hand, one take at a time, is uneven by nature. The people this tool is for are the people who recorded the data it learns from.

Seven people, one graduation project, two languages.

## Where my data work meets the models

Both recognisers read tensors this pipeline produced. The chain, track by track:

| Step | Arabic (EgySL) | English (ASL Citizen) |
| --- | --- | --- |
| Raw input | 5,634 videos the team recorded | ASL Citizen clips |
| My pipeline | `src/preprocess.py` | `src/preprocess_asl.py` |
| What the model reads | `(N, 80, 162)` tensors plus a label map | `(3, 64, 115)` tensor per clip |
| Team's classifier | Transformer encoder + BiLSTM | CTR-GCN, Joints stream |
| Top-1 on test | 85.35% | 81.87% |

Neither model touches a raw video frame: every sample either of them saw came out of this pipeline. The architectures and the training are my teammates' work; the tensors they trained on are mine.

## The two datasets

| Property | ASL Citizen (English) | EgySL (Arabic) |
| --- | --- | --- |
| Source | Public research dataset from Microsoft Research | Recorded from scratch for this project |
| Word classes | 2,731 | 408 |
| Video instances | 83,000+ | 5,634 |
| Signers | n/a | 19 (IDs 1-10, 15-23) |
| Labels | n/a | Franco-Arabic / Arabizi (`3aiz`, `5amsa`) |
| Recording | n/a | Front-facing selfie camera, upper-body framing |
| Resolution and frame rate | n/a | 368x640 to 1440x1440, 23.4 to 60 fps |
| Clip length | n/a | 0.5 to 4.1 s |
| Landmarks per frame | 115: 33 body + 42 hand + 40 lip | 54: 12 pose + 21 left hand + 21 right hand |
| Tensor the pipeline produces | `(3, 64, 115)` | `(80, 162)` |

![A slice of the raw dataset folders](assets/dataset-structure.png)

*Screenshot of the raw corpus: one folder per word class, and the folder name is the label the pipeline reads. This is a slice of the 408 folders.*

![Clip files inside one word folder](assets/clip-naming.png)

*The clips inside `3adwa`. The file name carries the word, the signer id and the clip number, so `3adwa__6_1.mp4` is signer 6's first clip. This one word has fifteen clips from three signers, ids 6, 15 and 20; twelve are in this crop.*

ASL Citizen is not redistributed here. It is public and available from Microsoft Research under its own terms. The EgySL corpus was built for this project and is not published in full.

### How much data each word had

![Word classes by data tier](assets/class-tiers.png)

408 word classes, spread very unevenly: 86 words had three videos or fewer, 294 had eleven or more.

## The pipeline, as built

Two scripts, one per dataset, both in `src/`. This section follows the EgySL side, `src/preprocess.py`: one file, nine steps. The ASL Citizen side, `src/preprocess_asl.py`, is under [The English side](#the-english-side). `docs/implementation-notes.md` follows both against the code. `docs/preprocessing-pipeline.md` is the design write-up for the Arabic pipeline: it covers the full analysis, including stages the final script simplified.

Stack: Python, OpenCV, MediaPipe Tasks API, NumPy, SciPy, scikit-learn, tqdm. Point it at a folder of videos with one subfolder per word, on any machine.

![Pipeline flow](assets/pipeline.png)

The figure under [See the landmarks on one clip](#see-the-landmarks-on-one-clip) is what this extraction produces for one clip from the corpus.


| Setting | Value |
| --- | --- |
| Frames per clip | 80 |
| Landmarks per frame | 54: 12 pose, 21 left hand, 21 right hand |
| Features per frame | 162, three coordinates per landmark |
| Augmentation floor | 60 training samples per class |
| Split | per class 80/10/10, seed 42 |

1. **Discovery.** Each subfolder under the raw video root is one word class, and its name is the label, so `3adwa__6_1.mp4` is signer 6's first clip for the word `3adwa`. `.mp4`, `.mov`, `.MOV` and `.avi` are picked up. The signer id and video number are parsed from the filename, including the single-underscore variant; the signer id is recorded, and the split later pools all signers.
2. **Extraction.** MediaPipe's Tasks API, a `HandLandmarker` with `num_hands=2` and a `PoseLandmarker`, all thresholds at 0.5. Every frame gives 12 pose points (indices 11 to 22: shoulders, elbows, wrists and three hand points), 21 left-hand points and 21 right-hand points, each with x, y and z. Points the detector misses are zeros. There is no brightness or contrast handling.
3. **Trimming.** The clip is cut down to the window between the first and last frame where a hand is detected, plus a two-frame buffer on each side. If that leaves fewer than 5 frames, the original clip is used.
4. **Normalization.** Per frame, the shoulder midpoint (pose points 11 and 12) is subtracted from every landmark, and all three coordinates are divided by the shoulder width. Frames where a shoulder was not detected are left as they are.
5. **Resampling.** Cubic interpolation onto 80 evenly spaced points, linear for clips under 4 frames, so every sample has the same length.
6. **Augmentation.** Each class is topped up to 60 training samples: pick one of its own clips at random, apply 2 to 4 random transforms, repeat. The pool is Gaussian noise (sigma 0.005 to 0.02), speed change (0.8x to 1.2x), rotation in the xy plane (±15°), uniform scale (0.85x to 1.15x), translation (±0.1 on each axis), and frame dropout (1 to 3 frames replaced by the average of their neighbours). Validation and test are never augmented.
7. **Splitting.** Per class: shuffle with seed 42, then 80/10/10, with at least one clip in train and one in validation, and a fallback that moves one clip into test when a class of 3 or more would otherwise get none. The split runs before augmentation, so no synthetic sample can cross a partition boundary.
8. **Checkpointing.** Extraction state is pickled every 100 videos, so a Colab session that dies resumes instead of starting over.
9. **Export.** Six arrays and two JSON files, listed below.

![The 54-point landmark set](assets/landmarks.png)

Before extraction there was a corpus audit: 73 file-level repairs, 13 duplicate folders merged, 45 filenames fixed, 15 duplicate copies deleted, 12 label mismatches resolved by trusting the folder name. That audit ran outside this script, and the design write-up documents it.

### Output artifacts

| File | Shape | Contents |
| --- | --- | --- |
| `train_X.npy` | `(N_train, 80, 162)` float32 | Training tensors, real plus augmented |
| `train_y.npy` | `(N_train,)` int64 | Training labels |
| `val_X.npy`, `val_y.npy` | `(N_val, 80, 162)`, `(N_val,)` | Validation, real recordings only |
| `test_X.npy`, `test_y.npy` | `(N_test, 80, 162)`, `(N_test,)` | Test, real recordings only |
| `label_map.json` | JSON | Index to word, in `LabelEncoder` order |
| `dataset_stats.json` | JSON | Class count, frame count, feature dimension, partition sizes |

### The English side

ASL Citizen is a different dataset, so this side answers it differently. Two choices carry the whole difference, and both follow the data.

**The split comes with the dataset.** ASL Citizen publishes `train.csv`, `val.csv` and `test.csv`, and `src/preprocess_asl.py` reads them as they are and writes one chunk set per split. Using the published partition is what keeps the numbers comparable with the baselines published for ASL Citizen; a split of my own would have measured something else. The EgySL corpus arrived as folders with no partitions, which is why the Arabic side builds one, per class, with a fixed seed.

**The landmark set and the anchor follow what each dataset gives you.** The English side keeps 40 lip points and centres each clip on the nose. The EgySL side keeps no face points: the design write-up records why, that the full face mesh would take the graph from 75 to 543 nodes, which is disproportionate and prone to overfitting at roughly 14 clips per word. It anchors on the shoulder midpoint instead of the hips, because the selfie framing often leaves the hips out of frame. Both sides then scale by shoulder width, so how far the signer stood from the camera stops mattering in either.

Per clip, the English side samples 64 frames uniformly, extracts 115 landmarks with MediaPipe Holistic (33 pose, 21 + 21 hand, 40 lip), interpolates detections it missed over time, centres on the nose, scales by shoulder width, and stores `(3, 64, 115)` float32 in `.npz` chunks of 256 samples, with `y` and `video_ids` beside `x` and one `label_map.json` for the three splits. Nothing is augmented: the published split is used as it stands, so no synthetic sample crosses a partition.

## Run it

```bash
pip install -r requirements.txt

# one subfolder per word, clips named word__signerID_num.mp4
python src/preprocess.py --raw-videos /path/to/raw_videos --output-dir processed_dataset
```

Defaults: `raw_videos/` and `processed_dataset/` in the current directory, 80 frames per clip, 60 samples per class. The first run downloads the two MediaPipe model files into `models/` (about 17 MB), which is the only step that needs internet.

### See the landmarks on one clip

```bash
python src/demo_skeleton.py --video path/to/clip.mp4 --out skeleton.png
```

It runs the same extraction, normalization and resampling as `src/preprocess.py` on that clip, importing those functions rather than copying them, and writes a three-panel PNG with the 54 landmarks drawn over the first, middle and last frame. It prints the tensor shape the pipeline produces for the clip. The two MediaPipe models are downloaded into `models/` on first run.

![The 54 extracted landmarks on one clip from the corpus](assets/skeleton-demo.png)

*One clip from the corpus, 478x850 at 30 fps, 26 frames, 0.87 s, with the landmarks drawn on the first, middle and last frame. The signer's face is blurred. Blue is the pose chain (shoulders, elbows, wrists) and the pose dots, red is the hand skeleton. This framing crops the arms, so some pose points fall outside the picture and the chain runs off the edge of the panel; that is why the shoulder, not the frame edge, is the anchor.*

### The English script

```bash
pip install -r requirements-asl.txt

# ASL Citizen root, holding videos/ and the dataset's own train.csv, val.csv, test.csv in splits/
python src/preprocess_asl.py --dataset-root /path/to/ASL_Citizen --output-dir processed_asl
```

The script needs MediaPipe's legacy Solutions API, which current releases removed, so `requirements-asl.txt` pins `mediapipe==0.10.21` with `numpy<2`. On mediapipe 1.3.0 it stops at the start with a message naming that file, rather than failing partway through a run. `--frames`, `--chunk-size` and `--save-dtype` override the defaults of 64 frames, 256 samples per chunk and float32.

Smoke-tested on Python 3.10 with mediapipe 1.3.0 against a six-clip synthetic fixture (two words, three clips each). It wrote `train_X` of shape (120, 80, 162), `val_X` (2, 80, 162) and `test_X` (2, 80, 162), with `--frames 40 --min-samples-per-word 4` giving (8, 40, 162) training instead. `--max-copies-per-clip 10` caps what one clip may contribute, and on this fixture that brings training down to (22, 80, 162), because a single clip per word reaches the training split and each is limited to ten copies.

The English script was smoke-tested the same way, on Python 3.10 with mediapipe 0.10.21, against a five-clip synthetic fixture over three words plus one unreadable file. It wrote `train` (3, 3, 64, 115), `val` (2, 3, 64, 115) and `test` (1, 3, 64, 115), all float32, and reported the one clip missing from disk and the one it could not open.

### Notes on the code

The second commit in this repo is a set of post-run fixes: coordinate-scale handling, checkpoint safety, an optional cap on augmented copies per source clip (off by default), and a few smaller ones. The full list, including the harness work needed to run the script outside Colab, is in [docs/implementation-notes.md](docs/implementation-notes.md#changes-from-the-original-colab-script). Default settings and training set sizes are the same as the first commit's. The published metrics below come from the pipeline as it stood at the first commit.

The English script follows the same pattern: one commit holds the file exactly as it was written, the next holds the harness changes, and the one after fixes a single normalization case, all three listed in the implementation notes. Its extraction code is untouched.

## Tests

The Arabic script's own logic is covered by a pytest suite in `tests/`: shoulder normalization and the anchor fill for frames with a missed shoulder, resampling, trimming, the per-class split including the small-class rule, the augmentation floor and its optional copy cap, filename parsing, discovery and export. They run without MediaPipe and download no models.

```bash
pip install numpy==1.26.4 scipy==1.13.1 scikit-learn==1.5.2 opencv-python-headless==4.11.0.86 tqdm==4.66.5 pytest==8.3.3
python -m pytest
```

`.github/workflows/tests.yml` runs the same thing on every push and pull request.

## Results on these tensors

These are the numbers the team's classifiers reached on the data this pipeline produced. The models are my teammates' work; my part is everything upstream of them.

| Model | Data | Top-1 | Top-5 |
| --- | --- | --- | --- |
| Transformer encoder + BiLSTM, 294-dimensional per-frame features | EgySL | 85.35% (600/703) | 92.32% (649/703) |
| CTR-GCN, Joints stream | ASL Citizen | 81.87% | 96.09% |

The EgySL run: 408 classes, 24,480 training samples (real plus augmented), 530 validation and 703 test samples, 2,293,497 parameters, best validation accuracy 84.34%, early stop at epoch 118. On test, mean confidence was 88.6% when the model was right and 45.5% when it was wrong, and accuracy at a confidence of 80% or above was 96.4%. On ASL, the Joints stream alone came within 0.01% of the four-stream fusion (81.88% Top-1), so it shipped as the production model at a quarter of the inference latency.

![Training curve](assets/training-curve.png)

### Limitations

- 7 exact duplicate recordings across val and test (0.6% of 1,233). They are duplicates in the source corpus that landed in different partitions; augmentation never touches val or test.
- Per-class test coverage averages 1.7 samples: 703 test clips over 407 classes, with one class too small to reach the test split at all. Per-class accuracy is noisy even where the aggregate is not.
- The split pools all 19 signers, so these numbers measure new recordings from signers the model has already seen signing other words, not generalization to people it has never seen. A signer-holdout split was tried first and rejected: it left validation and test covering only 237 and 91 of the 408 classes.

## Problems found along the way

The design write-up records every problem the pipeline hit across its iterations. The last column says what the shipped script does about it: **Yes** if `src/preprocess.py` implements that fix, **No** if it does not, and **outside the script** for the repairs made to the corpus before extraction ran.

| # | Problem | What it did | What the write-up records | In the shipped script? |
| --- | --- | --- | --- | --- |
| 1 | Duplicate folders from inconsistent transliteration | 13 words under-counted | Folders merged, no filename collisions | Outside the script |
| 2 | Single-underscore filename separator | 45 videos invisible to the manifest builder | Automated rename with a double-application guard | Outside the script |
| 3 | Windows duplicate file copies | 15 redundant files | Pattern matched and deleted | Outside the script |
| 4 | Filename prefix not matching its folder | 12 folders with ambiguous labels | Folder name taken as the authoritative label | Yes |
| 5 | Frame brightness around 60/255 | 9 classes with zero hand detections | CLAHE before extraction | No |
| 6 | Hip-based normalization anchor | Anchor drift of ±0.035 units, hips often out of frame | Shoulder midpoint anchor, shoulder width scale | Yes |
| 7 | Raw visibility score as a model feature | Model could learn lighting confidence instead of signs | Replaced with a binary detection flag | No |
| 8 | Undetected joints defaulting to (0, 0) | A missing hand looked like a hand on the chest | Forward and backward fill from the nearest valid frame | No |
| 9 | Quality filter skipped for original samples | Poor originals went into train, validation and test unchecked | Filter applied to every sample at export | No |
| 10 | Temporal reversal augmentation | Reversed directional signs became wrong or invalid signs, straight label noise | Technique removed | Yes |
| 11 | Fixed 64-frame resampling | Up to 33% compression of longer clips | Raised to 80 frames | Yes |
| 12 | Signer-holdout split | Validation and test covered 58% and 22% of classes, per-class accuracy 7.47% behind a 49.75% aggregate | Per-class 80/10/10 stratified split | Yes |
| 13 | Augmentation before splitting | Near-duplicate leakage inflated validation accuracy | Augmentation restricted to post-split training data | Yes |

## Repo layout

```
NABRAH-Data-Pipeline/
├── README.md
├── LICENSE
├── requirements.txt                # Arabic pipeline: MediaPipe Tasks, SciPy, scikit-learn
├── requirements-asl.txt            # English pipeline: MediaPipe pinned to 0.10.21
├── .gitignore
├── .github/workflows/tests.yml     # pytest on every push and pull request
├── assets/                         # the seven figures in this README
├── docs/
│   ├── preprocessing-pipeline.md   # design write-up: full analysis, decisions, iterations
│   └── implementation-notes.md     # as-built: both scripts, against the code
├── tests/
│   ├── conftest.py                 # path setup, and a MediaPipe stub when it is absent
│   └── test_preprocess.py          # the Arabic script's logic
└── src/
    ├── README.md
    ├── preprocess.py               # the EgySL pipeline, end to end
    ├── preprocess_asl.py           # the ASL Citizen pipeline, end to end
    └── demo_skeleton.py            # draws the 54 landmarks over one clip
```

## More

The full graduation-project thesis, with the model architectures, the application and the other six parts, is available on request.
