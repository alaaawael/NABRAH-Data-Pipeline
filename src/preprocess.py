"""Egyptian Sign Language — preprocessing pipeline (standalone version).

Run-to-run harness changes versus the original Colab script:
  1. The hard-coded /content/drive paths are gone. They are argparse options now:
     --raw-videos, --output-dir, --frames, --min-samples-per-word, with defaults
     that work on a normal machine (raw_videos/ and processed_dataset/ in the
     current directory, 80 frames, 60 samples per class).
  2. Creating the output directory and computing the checkpoint path moved out of
     module import time into run_pipeline(), so importing this file writes nothing.
  3. FRAMES_PER_SEQ and MIN_SAMPLES_PER_WORD are still the defaults, but they are
     read through CONFIG so the CLI can override them. resample_sequence() now
     defaults target_len to None and reads CONFIG["frames"].
  4. The two MediaPipe .task files used to be expected in the working directory.
     They are downloaded into models/ on first run if missing, from Google's
     published MediaPipe model storage (URLs in MODEL_URLS).
  5. The "No videos found" error now names --raw-videos instead of a Colab shortcut.
  6. requirements.txt added alongside this file.

Post-run fixes. These came after the training runs whose numbers the README
quotes, so 85.35% Top-1 and 92.32% Top-5 were measured with the original
pipeline, not with this file:
  7. Mixed coordinate scales. Frames where a shoulder is missing used to stay in
     raw image coordinates while the rest of the clip was in shoulder-width units.
     Such frames now take the nearest valid anchor and scale (forward fill, then
     backward fill), and a clip with no valid anchor at all is skipped and counted.
  8. The checkpoint ignored configuration and corpus changes. It now stores the
     extraction settings and a digest of the input file list, and refuses to
     resume when either differs, naming --no-resume and a fresh --output-dir.
  9. Two hand detections with the same handedness used to overwrite each other.
     The higher-confidence one now wins.
 10. A class with a single source clip used to become 60 copies of it. There is now
     an optional cap on augmented copies per source clip (--max-copies-per-clip).
     It is off by default (0 = unlimited), so the default behaviour and the training
     set sizes are the same as before; with a cap set, the classes where it binds
     are logged and written into dataset_stats.json.
 11. The "translate" transform shifted the shoulder anchor after normalization, so
     it was removed from the pool. The remaining transforms are unchanged.
 12. The "dropout" transform replaced frames in place, so adjacent picks could read
     an already-replaced neighbour. It now reads from a snapshot.
 13. Filenames with no readable signer id were included silently. They now warn
     once per file and are counted in dataset_stats.json.

Unchanged on purpose: the small-class split rule. A class with one or two clips
cannot fill three partitions, so it lands in train (and validation) only. That is
intentional and documented rather than fixed.

Usage:
    python preprocess.py --raw-videos /path/to/raw_videos --output-dir /path/to/out
"""

import argparse
import hashlib
import os
import pickle
import shutil
import urllib.request
import warnings

import cv2
import json
import numpy as np
from scipy.interpolate import interp1d
from sklearn.preprocessing import LabelEncoder
from tqdm import tqdm

# Import the modern Tasks API
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────
N_LANDMARKS          = 54
N_COORDS             = 3
FEATURE_DIM          = N_LANDMARKS * N_COORDS  # 162 features

MODELS_DIR           = "models"
MODEL_URLS           = {
    "hand_landmarker.task": "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
    "pose_landmarker.task": "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task",
}

CONFIG = {
    "raw_videos":            "raw_videos",
    "output_dir":            "processed_dataset",
    "frames":                80,
    "min_samples_per_word":  60,
    "max_copies_per_clip":   0,   # 0 = unlimited
}

CHECKPOINT_NAME      = "extraction_checkpoint.pkl"
CHECKPOINT_VERSION   = 2

# Things worth reporting that are discovered while the pipeline runs.
RUN_NOTES = {
    "files_without_signer_id": [],
    "classes_hitting_augmentation_cap": [],
}

# ─────────────────────────────────────────────
# MODEL ASSETS
# ─────────────────────────────────────────────
def ensure_models(models_dir: str = MODELS_DIR):
    """Download the MediaPipe .task files once, if they are not already there."""
    os.makedirs(models_dir, exist_ok=True)
    for fname, url in MODEL_URLS.items():
        dest = os.path.join(models_dir, fname)
        if os.path.exists(dest) and os.path.getsize(dest) > 0:
            continue
        print(f"[Models] Downloading {fname} -> {dest}")
        with urllib.request.urlopen(url, timeout=300) as response, open(dest, "wb") as out:
            shutil.copyfileobj(response, out)
    return models_dir

# ─────────────────────────────────────────────
# STEP 1 — VIDEO DISCOVERY
# ─────────────────────────────────────────────
def discover_videos(root: str):
    records = []
    valid_exts = {".mp4", ".mov", ".MOV", ".avi"}

    for word_dir in sorted(os.listdir(root)):
        word_path = os.path.join(root, word_dir)
        if not os.path.isdir(word_path): continue

        for fname in sorted(os.listdir(word_path)):
            ext = os.path.splitext(fname)[1]
            if ext not in valid_exts: continue

            full_path = os.path.join(word_path, fname)
            signer_id, video_num = _parse_filename(fname)

            if signer_id is None:
                rel = os.path.relpath(full_path, root)
                RUN_NOTES["files_without_signer_id"].append(rel)
                print(f"[Warn] No signer id in filename: {rel}. Kept, signer_id=None.")

            records.append({
                "path":      full_path,
                "word":      word_dir,
                "signer_id": signer_id,
                "video_num": video_num,
            })

    print(f"[Discover] Found {len(records)} videos across {len(set(r['word'] for r in records))} words.")
    return records

def _parse_filename(fname: str):
    stem = os.path.splitext(fname)[0]
    if "__" in stem:
        parts = stem.split("__", 1)[1].rsplit("_", 1)
    else:
        parts = stem.rsplit("_", 2)[1:]
    try:
        signer_id  = int(parts[0])
        video_num  = int(parts[1]) if len(parts) > 1 else 0
        return signer_id, video_num
    except (ValueError, IndexError):
        return None, None

# ─────────────────────────────────────────────
# STEP 2 — TASKS API EXTRACTION
# ─────────────────────────────────────────────
class LandmarkExtractor:
    def __init__(self, models_dir: str = MODELS_DIR):
        base_options_hand = python.BaseOptions(model_asset_path=os.path.join(models_dir, "hand_landmarker.task"))
        options_hand = vision.HandLandmarkerOptions(
            base_options=base_options_hand,
            num_hands=2,
            min_hand_detection_confidence=0.5,
            min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5)
        self.hand_landmarker = vision.HandLandmarker.create_from_options(options_hand)

        base_options_pose = python.BaseOptions(model_asset_path=os.path.join(models_dir, "pose_landmarker.task"))
        options_pose = vision.PoseLandmarkerOptions(
            base_options=base_options_pose,
            min_pose_detection_confidence=0.5,
            min_pose_presence_confidence=0.5,
            min_tracking_confidence=0.5)
        self.pose_landmarker = vision.PoseLandmarker.create_from_options(options_pose)

    def extract(self, video_path: str):
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened(): return None
        landmarks_list = []

        while True:
            ret, frame = cap.read()
            if not ret: break

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

            pose_result = self.pose_landmarker.detect(mp_image)
            hand_result = self.hand_landmarker.detect(mp_image)

            if pose_result.pose_landmarks:
                pose = np.array([[lm.x, lm.y, lm.z] for lm in pose_result.pose_landmarks[0][11:23]])
            else:
                pose = np.zeros((12, 3))

            lh = np.zeros((21, 3))
            rh = np.zeros((21, 3))

            if hand_result.hand_landmarks:
                # Keep the highest-confidence detection per handedness label, so a
                # second detection with the same label cannot overwrite the first.
                best = {}
                for idx, handedness in enumerate(hand_result.handedness):
                    hand_label = handedness[0].category_name
                    score = float(handedness[0].score)
                    if hand_label not in ("Left", "Right"): continue
                    if hand_label in best and best[hand_label][0] >= score: continue
                    best[hand_label] = (score, np.array([[lm.x, lm.y, lm.z]
                                                         for lm in hand_result.hand_landmarks[idx]]))
                if "Left" in best:  lh = best["Left"][1]
                if "Right" in best: rh = best["Right"][1]

            frame_lms = np.vstack([pose, lh, rh]).flatten()
            landmarks_list.append(frame_lms)

        cap.release()
        if len(landmarks_list) == 0: return None
        return np.array(landmarks_list, dtype=np.float32)

    def close(self):
        self.hand_landmarker.close()
        self.pose_landmarker.close()

# ─────────────────────────────────────────────
# STEP 3 — TRIM DEAD FRAMES
# ─────────────────────────────────────────────
def trim_sign_boundaries(landmarks: np.ndarray, buffer_frames: int = 2):
    T = len(landmarks)
    if T == 0: return landmarks

    hand_data = landmarks[:, 36:]
    active_frames = np.where(np.sum(np.abs(hand_data), axis=1) > 0)[0]

    if len(active_frames) == 0: return landmarks

    start = max(0, active_frames[0] - buffer_frames)
    end   = min(T - 1, active_frames[-1] + buffer_frames)
    trimmed = landmarks[start:end + 1]

    if len(trimmed) < 5: return landmarks
    return trimmed

# ─────────────────────────────────────────────
# STEP 4 — NORMALIZE POSITION (SHOULDER ANCHOR)
# ─────────────────────────────────────────────
def normalize_landmarks(landmarks: np.ndarray) -> np.ndarray:
    """Centre on the shoulder midpoint and scale by shoulder width.

    Every frame in the output is in the same units. A frame whose shoulders were
    not both detected borrows the nearest valid anchor and scale (forward fill,
    then backward fill) instead of staying in raw image coordinates. A clip with
    no valid anchor anywhere comes back empty and is skipped by the caller.
    """
    T = len(landmarks)
    pts = landmarks.reshape(T, N_LANDMARKS, N_COORDS).copy()

    anchors = np.full((T, N_COORDS), np.nan, dtype=np.float64)
    scales  = np.full(T, np.nan, dtype=np.float64)

    for t in range(T):
        left_shoulder = pts[t, 0]
        right_shoulder = pts[t, 1]

        if np.all(left_shoulder == 0) or np.all(right_shoulder == 0): continue

        anchors[t] = (left_shoulder + right_shoulder) / 2.0
        scales[t]  = np.linalg.norm(left_shoulder - right_shoulder)

    last = None
    for t in range(T):
        if not np.isnan(scales[t]): last = (anchors[t], scales[t])
        elif last is not None:      anchors[t], scales[t] = last
    last = None
    for t in range(T - 1, -1, -1):
        if not np.isnan(scales[t]): last = (anchors[t], scales[t])
        elif last is not None:      anchors[t], scales[t] = last

    valid = (~np.isnan(scales)) & (scales > 1e-6)
    if not valid.any():
        return np.zeros((0, FEATURE_DIM), dtype=np.float32)

    pts     = pts[valid]
    anchors = anchors[valid]
    scales  = scales[valid]

    pts -= anchors[:, None, :]
    pts /= scales[:, None, None]

    return pts.reshape(len(pts), FEATURE_DIM).astype(np.float32)

# ─────────────────────────────────────────────
# STEP 5 — TEMPORAL RESAMPLING
# ─────────────────────────────────────────────
def resample_sequence(landmarks: np.ndarray, target_len: int = None) -> np.ndarray:
    if target_len is None: target_len = CONFIG["frames"]
    T = len(landmarks)
    if T == target_len: return landmarks
    if T < 2: return np.tile(landmarks[0:1], (target_len, 1))

    x_old = np.linspace(0, 1, T)
    x_new = np.linspace(0, 1, target_len)
    kind = "cubic" if T >= 4 else "linear"

    f = interp1d(x_old, landmarks, axis=0, kind=kind)
    return f(x_new).astype(np.float32)

# ─────────────────────────────────────────────
# STEP 6 — AUGMENTATION
# ─────────────────────────────────────────────
def augment_sequence(seq: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    seq = seq.copy()
    T = len(seq)
    pts = seq.reshape(T, N_LANDMARKS, N_COORDS)

    aug_pool = ["noise", "speed", "rotate", "scale", "dropout"]
    n_augs = rng.integers(2, 5)
    chosen = rng.choice(aug_pool, size=n_augs, replace=False)

    for aug in chosen:
        if aug == "noise":
            sigma = rng.uniform(0.005, 0.02)
            pts += rng.normal(0, sigma, pts.shape).astype(np.float32)
        elif aug == "speed":
            factor = rng.uniform(0.8, 1.2)
            new_T  = max(4, int(T * factor))
            x_old  = np.linspace(0, 1, T)
            x_new  = np.linspace(0, 1, new_T)
            flat   = pts.reshape(T, FEATURE_DIM)
            kind   = "cubic" if T >= 4 else "linear"
            f      = interp1d(x_old, flat, axis=0, kind=kind)
            flat   = f(x_new).astype(np.float32)
            x2, x3 = np.linspace(0, 1, new_T), np.linspace(0, 1, T)
            f2 = interp1d(x2, flat, axis=0, kind="linear")
            pts = f2(x3).reshape(T, N_LANDMARKS, N_COORDS).astype(np.float32)
        elif aug == "rotate":
            angle = rng.uniform(-15, 15) * np.pi / 180
            cos_a, sin_a = np.cos(angle), np.sin(angle)
            rot = np.array([[cos_a, -sin_a], [sin_a, cos_a]], dtype=np.float32)
            xy = pts[:, :, :2].reshape(-1, 2)
            pts[:, :, :2] = (rot @ xy.T).T.reshape(T, N_LANDMARKS, 2)
        elif aug == "scale": pts *= rng.uniform(0.85, 1.15)
        elif aug == "dropout":
            drop_idx = rng.choice(T, size=rng.integers(1, 4), replace=False)
            snapshot = pts.copy()
            for di in drop_idx:
                pts[di] = (snapshot[max(0, di - 1)] + snapshot[min(T - 1, di + 1)]) / 2.0

    return pts.reshape(T, FEATURE_DIM).astype(np.float32)

def augment_word_samples(samples: list, target_count: int, rng: np.random.Generator,
                         max_copies_per_clip: int = None) -> list:
    """Top a class up to target_count, with an optional cap on copies from any one clip.

    max_copies_per_clip = 0 means no cap: the class is filled to target_count however
    many copies of each source clip that takes, which is what the original pipeline did.
    """
    if max_copies_per_clip is None: max_copies_per_clip = CONFIG["max_copies_per_clip"]
    if len(samples) >= target_count: return samples

    augmented = list(samples)
    copies    = [0] * len(samples)

    while len(augmented) < target_count:
        if max_copies_per_clip > 0:
            open_sources = [i for i in range(len(samples)) if copies[i] < max_copies_per_clip]
        else:
            open_sources = list(range(len(samples)))
        if not open_sources: break
        i = open_sources[int(rng.integers(0, len(open_sources)))]
        augmented.append(augment_sequence(samples[i], rng))
        copies[i] += 1

    return augmented

# ─────────────────────────────────────────────
# STEP 7 — THE AUTO-RESUME PIPELINE
# ─────────────────────────────────────────────
def _input_digest(records: list) -> str:
    digest = hashlib.sha256()
    for path in sorted(r["path"] for r in records):
        digest.update(path.encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()

def _checkpoint_config() -> dict:
    return {"frames": CONFIG["frames"], "n_landmarks": N_LANDMARKS, "n_coords": N_COORDS}

def _incompatible(reason: str) -> RuntimeError:
    return RuntimeError(
        f"{reason}\n"
        "The checkpoint in this output directory was written for a different run. "
        "Pass a fresh --output-dir, or add --no-resume to overwrite it."
    )

def process_all_videos(records: list, resume: bool = True):
    checkpoint_file = os.path.join(CONFIG["output_dir"], CHECKPOINT_NAME)
    digest = _input_digest(records)
    config = _checkpoint_config()

    word_to_samples = {}
    processed_paths = set()

    if resume and os.path.exists(checkpoint_file):
        with open(checkpoint_file, 'rb') as f:
            payload = pickle.load(f)

        if not isinstance(payload, dict) or payload.get("version") != CHECKPOINT_VERSION:
            raise _incompatible("This checkpoint is in an older format.")

        if payload.get("config") != config:
            raise _incompatible(
                f"Checkpoint settings {payload.get('config')} do not match this run's {config}.")

        if payload.get("digest") != digest:
            raise _incompatible("The set of input videos changed since this checkpoint was written.")

        word_to_samples = payload["word_to_samples"]
        processed_paths = set(payload["processed_paths"])
        print(f"\n🔄 Resuming from checkpoint! Skipped {len(processed_paths)} videos.")

    def save_checkpoint():
        with open(checkpoint_file, 'wb') as f:
            pickle.dump({
                "version":         CHECKPOINT_VERSION,
                "config":          config,
                "digest":          digest,
                "word_to_samples": word_to_samples,
                "processed_paths": processed_paths,
            }, f)

    extractor = LandmarkExtractor()
    failed = 0
    no_anchor = 0

    for i, rec in enumerate(tqdm(records, desc="Extracting landmarks")):
        if rec["path"] in processed_paths:
            continue

        landmarks = extractor.extract(rec["path"])
        if landmarks is None:
            failed += 1
        else:
            trimmed = trim_sign_boundaries(landmarks)
            normed = normalize_landmarks(trimmed)
            if len(normed) == 0:
                # No frame in this clip had both shoulders: nothing to normalize to.
                no_anchor += 1
            else:
                seq = resample_sequence(normed, CONFIG["frames"])

                word = rec["word"]
                if word not in word_to_samples: word_to_samples[word] = []
                word_to_samples[word].append((seq, rec["signer_id"]))

        processed_paths.add(rec["path"])

        if i > 0 and i % 100 == 0:
            save_checkpoint()

    save_checkpoint()

    extractor.close()
    print(f"\n[Extract] Done. Failed/Corrupted videos skipped: {failed}")
    print(f"[Extract] Clips skipped for having no detectable shoulders: {no_anchor}")
    return word_to_samples

# ─────────────────────────────────────────────
# STEP 8 — ENROLLED SIGNER SPLIT & AUGMENT
# ─────────────────────────────────────────────
def split_enrolled_signers(word_to_samples: dict):
    """
    Pools all signers together and splits 80% Train, 10% Val, 10% Test
    per class BEFORE any augmentations happen.

    Intentional: a class with one or two clips cannot fill three partitions, so
    it lands in train (and validation) only and contributes no test samples.
    """
    train_seqs, train_labels = [], []
    val_seqs, val_labels = [], []
    test_seqs, test_labels = [], []

    # Using a fixed seed so your split is identical every time you run it
    rng = np.random.default_rng(42)

    for word, sample_list in word_to_samples.items():
        # Shuffle the videos for this specific word
        rng.shuffle(sample_list)

        n = len(sample_list)
        n_train = max(1, int(n * 0.8))
        n_val   = max(1, int(n * 0.1))
        n_test  = n - n_train - n_val

        # Fallback for incredibly small classes
        if n_test <= 0 and n >= 3:
            n_train -= 1
            n_test += 1

        for i, (seq, signer_id) in enumerate(sample_list):
            if i < n_train:
                train_seqs.append(seq)
                train_labels.append(word)
            elif i < n_train + n_val:
                val_seqs.append(seq)
                val_labels.append(word)
            else:
                test_seqs.append(seq)
                test_labels.append(word)

    return (np.array(train_seqs), train_labels,
            np.array(val_seqs), val_labels,
            np.array(test_seqs), test_labels)

def augment_training_set(train_seqs: np.ndarray, train_labels: list, seed: int = 42):
    rng = np.random.default_rng(seed)
    word_to_idx = {}
    for i, label in enumerate(train_labels):
        word_to_idx.setdefault(label, []).append(i)

    all_seqs, all_labels = [], []
    for word, indices in word_to_idx.items():
        seqs = [train_seqs[i] for i in indices]
        augmented = augment_word_samples(seqs, CONFIG["min_samples_per_word"], rng)
        if len(augmented) < CONFIG["min_samples_per_word"] and CONFIG["max_copies_per_clip"] > 0:
            RUN_NOTES["classes_hitting_augmentation_cap"].append(word)
            print(f"[Augment] Cap reached for '{word}': {len(seqs)} source clips x "
                  f"{CONFIG['max_copies_per_clip']} copies = {len(augmented)} samples.")
        all_seqs.extend(augmented)
        all_labels.extend([word] * len(augmented))

    return np.array(all_seqs, dtype=np.float32), all_labels

def encode_and_save(train_X, train_y_raw, val_X, val_y_raw, test_X, test_y_raw, output_dir: str):
    os.makedirs(output_dir, exist_ok=True)
    le = LabelEncoder()
    le.fit(train_y_raw + val_y_raw + test_y_raw)

    train_y = le.transform(train_y_raw).astype(np.int64)
    val_y   = le.transform(val_y_raw).astype(np.int64)
    test_y  = le.transform(test_y_raw).astype(np.int64)

    np.save(os.path.join(output_dir, "train_X.npy"), train_X)
    np.save(os.path.join(output_dir, "train_y.npy"), train_y)
    np.save(os.path.join(output_dir, "val_X.npy"),   val_X)
    np.save(os.path.join(output_dir, "val_y.npy"),   val_y)
    np.save(os.path.join(output_dir, "test_X.npy"),  test_X)
    np.save(os.path.join(output_dir, "test_y.npy"),  test_y)

    label_map = {int(i): str(cls) for i, cls in enumerate(le.classes_)}
    with open(os.path.join(output_dir, "label_map.json"), "w", encoding="utf-8") as f:
        json.dump(label_map, f, ensure_ascii=False, indent=2)

    stats = {
        "n_classes":    len(le.classes_),
        "frames":       CONFIG["frames"],
        "feature_dim":  FEATURE_DIM,
        "train_size":   len(train_X),
        "val_size":     len(val_X),
        "test_size":    len(test_X),
        "min_samples_per_word":   CONFIG["min_samples_per_word"],
        "max_copies_per_clip":    CONFIG["max_copies_per_clip"],
        "files_without_signer_id": RUN_NOTES["files_without_signer_id"],
        "classes_hitting_augmentation_cap": RUN_NOTES["classes_hitting_augmentation_cap"],
    }
    with open(os.path.join(output_dir, "dataset_stats.json"), "w") as f:
        json.dump(stats, f, indent=2)

    print("\n[Save] Dataset saved to:", output_dir)
    print(f"       Shape   : ({CONFIG['frames']}, {FEATURE_DIM}) per sample")

def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Egyptian Sign Language preprocessing: raw word-folder videos to .npy tensors.")
    parser.add_argument("--raw-videos", default=CONFIG["raw_videos"],
                        help="Folder of word subfolders holding the raw clips (default: raw_videos)")
    parser.add_argument("--output-dir", default=CONFIG["output_dir"],
                        help="Where the .npy arrays and JSON files are written (default: processed_dataset)")
    parser.add_argument("--frames", type=int, default=CONFIG["frames"],
                        help="Frames every clip is resampled to (default: 80)")
    parser.add_argument("--min-samples-per-word", type=int, default=CONFIG["min_samples_per_word"],
                        help="Per-class floor the training partition is augmented to (default: 60)")
    parser.add_argument("--max-copies-per-clip", type=int, default=CONFIG["max_copies_per_clip"],
                        help="Cap on augmented copies any single source clip may contribute; "
                             "0 means unlimited (default: 0)")
    parser.add_argument("--no-resume", action="store_true",
                        help="Ignore and overwrite any checkpoint in the output directory")
    return parser.parse_args(argv)

def run_pipeline(args=None):
    if args is None:
        args = parse_args()
    CONFIG["raw_videos"] = args.raw_videos
    CONFIG["output_dir"] = args.output_dir
    CONFIG["frames"] = args.frames
    CONFIG["min_samples_per_word"] = args.min_samples_per_word
    CONFIG["max_copies_per_clip"] = args.max_copies_per_clip

    os.makedirs(CONFIG["output_dir"], exist_ok=True)

    print("=" * 60)
    print("Egyptian Sign Language — Enrolled Signer Preprocessing")
    print("=" * 60)
    print(f"[Config] raw videos      : {CONFIG['raw_videos']}")
    print(f"[Config] output dir      : {CONFIG['output_dir']}")
    print(f"[Config] frames          : {CONFIG['frames']}")
    print(f"[Config] samples/class   : {CONFIG['min_samples_per_word']}")
    cap = CONFIG["max_copies_per_clip"]
    print(f"[Config] copies/clip cap : {cap if cap > 0 else 'unlimited'}")

    ensure_models()

    records = discover_videos(CONFIG["raw_videos"])
    if len(records) == 0: raise RuntimeError("No videos found. Check the --raw-videos path.")

    word_to_samples = process_all_videos(records, resume=not args.no_resume)

    print("\n[Split] Pooling all signers and splitting 80/10/10...")
    train_X_raw, train_y_raw, val_X, val_y_raw, test_X, test_y_raw = split_enrolled_signers(word_to_samples)

    print(f"[Augment] Synthesizing extra training data to hit {CONFIG['min_samples_per_word']} samples per word...")
    # Notice we only pass train_X_raw here! Val and Test remain untouched.
    train_X, train_y_raw_aug = augment_training_set(train_X_raw, train_y_raw)

    encode_and_save(train_X, train_y_raw_aug, val_X, val_y_raw, test_X, test_y_raw, CONFIG["output_dir"])

    print("\n✅ [Done] Pipeline complete. Check your output folder for the dataset.")

if __name__ == "__main__":
    try:
        run_pipeline()
    except RuntimeError as exc:
        raise SystemExit(f"Error: {exc}")
